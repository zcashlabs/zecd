//! NU8 consensus upgrade end-to-end tests:
//!
//!   * `regtest_nu8_v7_coinbase_sends_and_rawtx` - activates NU8 early (height 16, above NU7's 12)
//!     so every coinbase in the wallet's scan window is a **ZIP 248 v7 coinbase**. Verifies:
//!     1. `getblockchaininfo` reports `NU8` (`42e13092`) active at the configured height;
//!     2. `getrawtransaction <coinbase_txid> 1` decodes the v7 coinbase (`version == 7`) on both
//!        the node and `zecd` (and raw hex matches);
//!     3. `z_shieldcoinbase` shields mature v7 coinbases into Ironwood;
//!     4. v6 Ironwood -> Ironwood, Ironwood -> transparent, and transparent -> Ironwood sends all
//!        succeed and confirm under NU8 (`version == 6`);
//!     5. ZIP 219 Sapling deposit closure rejects a post-NU8 payment to a Sapling-only receiver.
//!
//!   * `regtest_nu8_zip219_sapling_closure_and_drain` - activates NU8 late (height 200) so the
//!     wallet receives a **Sapling** note under NU7 before crossing NU8 activation. Post-NU8,
//!     verifies:
//!     1. ZIP 219 rejects external deposits into Sapling (Ironwood -> Sapling from the funder);
//!     2. Draining the pre-NU8 Sapling note to an Orchard/Ironwood receiver succeeds as a v6
//!        transaction, leaves ZERO remaining Sapling notes (change routes to Ironwood), and
//!        credits the resulting Ironwood note(s).
//!
//! Dedicated binary because each test controls `ZECD_REGTEST_NU63_HEIGHT`,
//! `ZECD_REGTEST_NU7_HEIGHT`, and `ZECD_REGTEST_NU8_HEIGHT` for its own chain schedule (serialized
//! via `SERIAL` so concurrent `--test-threads` cannot race on process env vars). Always uses the
//! built `zecd` binary for funding (never the pre-NU8 `ZECD_FUNDER_IMAGE`).
//!
//! Requires a node that accepts the `"NU8"` activation-height key (`zfnd/zebra >= 8.0.0-rc.0`,
//! `zakuracore/zakura >= 1.9.0`). Skips cleanly unless the selected node binary (`ZEBRAD_BIN` /
//! `ZAKURAD_BIN`) is set.

use std::time::{Duration, Instant};

use serde_json::{json, Value};
use zecd_regtest_harness::{
    attach_backend, derive_address_offline, pick_port, regtest_nu8_height, resolve_node_bin,
    start_funded_chain_live_with_schedule, zecd_bin, RegtestNode, Zebrad, Zecd, ZecdConfig,
    COINBASE_MATURITY, NU6_3_ACTIVATION_HEIGHT, NU8_ACTIVATION_HEIGHT,
};

/// NU7 activation height used across NU8 tests (above NU6.3's 8, multiple of 3 per ZIP 259).
const NU7_HEIGHT: u32 = 12;
/// Late NU8 activation height for the Sapling-drain test: past the ~138-block funded bring-up and
/// pre-NU8 Sapling funding so the wallet holds a confirmed Sapling note when NU8 activates.
const NU8_LATE_HEIGHT: u32 = 200;
/// NU8 consensus branch ID hex (lower-case, matching `getblockchaininfo.upgrades` keys).
const NU8_BRANCH_ID_HEX: &str = "42e13092";
/// Throwaway regtest mnemonic (same published test phrase as `regtest_coinbase.rs`).
const NU8_MINER_MNEMONIC: &str = "mechanic vehicle helmet decide plug gorilla frost dial october \
midnight culture idea mountain fame park social drip bid doctor scatter glance defy moment stage";
/// 1 ZEC in zatoshis.
const FUND_ZATOSHIS: u64 = 100_000_000;

const SYNC_TIMEOUT: Duration = Duration::from_secs(240);
const OP_TIMEOUT: Duration = Duration::from_secs(240);

/// Serializes tests in this binary because `set_var` mutates process-global activation-height
/// env vars inherited by spawned `zecd` / `Funder` processes.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn zebra_tip(zebrad: &Zebrad) -> u64 {
    zebrad
        .rpc("getblockcount", json!([]))
        .await
        .expect("node getblockcount")
        .as_u64()
        .expect("block count")
}

async fn sync_to_tip(zecd: &Zecd, zebrad: &Zebrad) {
    let tip = zebra_tip(zebrad).await;
    zecd.wait_until_synced(tip, SYNC_TIMEOUT)
        .await
        .expect("zecd sync to tip");
}

/// Wait for an async opid (`z_shieldcoinbase` / `z_sendmany`) to succeed and return its txid.
async fn await_op_txid(zecd: &Zecd, opid: &str) -> String {
    let waited = zecd
        .call(
            "z_waitforoperation",
            json!([opid, OP_TIMEOUT.as_secs() as i64]),
        )
        .await
        .expect("z_waitforoperation");
    assert_eq!(
        waited["finished"], true,
        "waiting on {opid} timed out: {waited}"
    );
    assert_eq!(
        waited["status"], "success",
        "operation {opid} did not succeed: {waited}"
    );
    let txid = waited["result"]["txid"]
        .as_str()
        .expect("op result txid")
        .to_string();
    // Reap the terminal operation entry.
    let _ = zecd.call("z_getoperationresult", json!([[opid]])).await;
    txid
}

/// Assert that a `z_sendmany` call is rejected — either synchronously at RPC time or as a failed
/// async operation — and return the error message for diagnostics.
async fn expect_sendmany_rejected(zecd: &Zecd, params: Value, label: &str) -> String {
    match zecd.call("z_sendmany", params).await {
        Err(e) => format!("{e}"),
        Ok(val) => {
            let opid = val
                .as_str()
                .unwrap_or_else(|| panic!("{label}: expected opid string, got {val}"));
            let waited = zecd
                .call(
                    "z_waitforoperation",
                    json!([opid, OP_TIMEOUT.as_secs() as i64]),
                )
                .await
                .expect("z_waitforoperation on expected failure");
            let _ = zecd.call("z_getoperationresult", json!([[opid]])).await;
            assert_eq!(
                waited["finished"], true,
                "{label}: waiting on {opid} timed out: {waited}"
            );
            assert_eq!(
                waited["status"], "failed",
                "{label}: expected failure under ZIP 219, but got: {waited}"
            );
            waited["error"]["message"]
                .as_str()
                .unwrap_or("")
                .to_string()
        }
    }
}

/// Mine one block at a time until `txid` has at least `min_confs` confirmations in `zecd`.
async fn confirm_tx(zecd: &Zecd, zebrad: &Zebrad, txid: &str, min_confs: i64) {
    let mut confirmed = false;
    for _ in 0..20 {
        zebrad.generate_blocks(1).await.expect("mine block");
        sync_to_tip(zecd, zebrad).await;
        if let Ok(tx) = zecd.call("gettransaction", json!([txid])).await {
            if tx["confirmations"].as_i64().unwrap_or(0) >= min_confs {
                confirmed = true;
                break;
            }
        }
    }
    assert!(
        confirmed,
        "tx {txid} did not reach {min_confs} confirmation(s)"
    );
}

#[tokio::test]
async fn regtest_nu8_v7_coinbase_sends_and_rawtx() {
    let _serial = SERIAL.lock().await;
    let Some(node_bin) = resolve_node_bin() else {
        eprintln!(
            "SKIP regtest_nu8_v7_coinbase_sends_and_rawtx: set {} to run the NU8 e2e. \
             The harness still compiled.",
            RegtestNode::from_env().bin_env()
        );
        return;
    };

    let nu8_height = regtest_nu8_height()
        .filter(|&h| h > NU7_HEIGHT)
        .unwrap_or(NU8_ACTIVATION_HEIGHT);
    std::env::set_var(
        "ZECD_REGTEST_NU63_HEIGHT",
        NU6_3_ACTIVATION_HEIGHT.to_string(),
    );
    std::env::set_var("ZECD_REGTEST_NU7_HEIGHT", NU7_HEIGHT.to_string());
    std::env::set_var("ZECD_REGTEST_NU8_HEIGHT", nu8_height.to_string());

    // 1. Offline-derive the wallet's miner t-address (index 0) and Orchard UA before the chain
    //    exists, so the node mines directly to zecd with no restart.
    let miner_taddr = derive_address_offline(NU8_MINER_MNEMONIC, "transparent", 0)
        .expect("derive miner t-address offline");
    let own_orchard_ua = derive_address_offline(NU8_MINER_MNEMONIC, "orchard", 0)
        .expect("derive own Orchard UA offline");

    // 2. Start node with NU6.3=8, NU7=12, NU8=nu8_height (default 16), mining to zecd.
    let zebrad = Zebrad::start_with_schedule(
        &node_bin,
        &miner_taddr,
        NU6_3_ACTIVATION_HEIGHT,
        Some(NU7_HEIGHT),
        Some(nu8_height),
    )
    .await
    .expect("start regtest node with NU8 scheduled");

    // Mine up to the block right before NU8 activation (heights 1..nu8_height-1). Restoring zecd
    // with birthday = nu8_height keeps every pre-NU8 coinbase below its birthday, so EVERY
    // coinbase output in the wallet is a post-NU8 v7 coinbase.
    let pre_nu8_blocks = nu8_height - 1;
    zebrad
        .generate_blocks(pre_nu8_blocks)
        .await
        .expect("mine pre-NU8 seed blocks");

    // 3. Start zecd with Sapling + Orchard + transparent enabled so we can exercise Ironwood,
    //    transparent sends, v7 coinbase shielding, AND ZIP 219 Sapling deposit rejection.
    let mut cfg = ZecdConfig::new(zebrad.rpc_port, pick_port().expect("pick zecd rpc port"));
    cfg.pools = Some((
        vec!["sapling".into(), "orchard".into()],
        vec!["orchard".into()],
    ));
    cfg.transparent = true;
    cfg.privacy_policy = Some("AllowRevealedAmounts".to_string());
    cfg.restore_mnemonic = Some(NU8_MINER_MNEMONIC.to_string());
    cfg.birthday = Some(nu8_height);
    let _zecd_lwd = attach_backend(&mut cfg, zebrad.rpc_port)
        .await
        .expect("attach backend");
    let zecd = Zecd::start(&cfg)
        .await
        .expect("start zecd against NU8 node");

    // 4. Mine enough post-NU8 blocks that the first several v7 coinbases (starting at nu8_height)
    //    clear the 100-block coinbase maturity window.
    let post_nu8_blocks = COINBASE_MATURITY + 12;
    zebrad
        .generate_blocks(post_nu8_blocks)
        .await
        .expect("mine post-NU8 v7 coinbases past maturity");
    sync_to_tip(&zecd, &zebrad).await;

    // 5. Verify `getblockchaininfo` reports NU8 active with the expected branch ID and height.
    let bci = zecd
        .call("getblockchaininfo", json!([]))
        .await
        .expect("getblockchaininfo");
    let nu8_entry = &bci["upgrades"][NU8_BRANCH_ID_HEX];
    assert_eq!(
        nu8_entry["name"],
        json!("NU8"),
        "getblockchaininfo must advertise NU8 under branch {NU8_BRANCH_ID_HEX}: {bci}"
    );
    assert_eq!(
        nu8_entry["status"],
        json!("active"),
        "NU8 must be active past height {nu8_height}: {bci}"
    );
    assert_eq!(
        nu8_entry["activationheight"],
        json!(nu8_height),
        "NU8 activationheight must match {nu8_height}: {bci}"
    );

    // 6. Verify v7 `getrawtransaction`: fetch the coinbase txid of the NU8 activation block and
    //    confirm both the node and zecd decode it as version 7 with intact outputs and raw hex.
    let nu8_block_hash = zebrad
        .rpc("getblockhash", json!([nu8_height]))
        .await
        .expect("node getblockhash(nu8_height)")
        .as_str()
        .expect("block hash string")
        .to_string();
    let nu8_block = zebrad
        .rpc("getblock", json!([nu8_block_hash, 1]))
        .await
        .expect("node getblock");
    let v7_cb_txid = nu8_block["tx"][0]
        .as_str()
        .expect("coinbase txid at NU8 height")
        .to_string();

    let node_v7_raw = zebrad
        .rpc("getrawtransaction", json!([v7_cb_txid, 1]))
        .await
        .expect("node verbose getrawtransaction on v7 coinbase");
    assert_eq!(
        node_v7_raw["version"],
        json!(7),
        "node coinbase at NU8 height {nu8_height} must be v7: {node_v7_raw}"
    );
    let node_v7_hex = zebrad
        .rpc("getrawtransaction", json!([v7_cb_txid, 0]))
        .await
        .expect("node hex getrawtransaction on v7 coinbase")
        .as_str()
        .expect("node hex string")
        .to_string();

    let zecd_v7_raw = zecd
        .call("getrawtransaction", json!([v7_cb_txid, 1]))
        .await
        .expect("zecd verbose getrawtransaction on v7 coinbase");
    assert_eq!(
        zecd_v7_raw["txid"],
        json!(v7_cb_txid),
        "zecd v7 getrawtransaction txid mismatch: {zecd_v7_raw}"
    );
    assert_eq!(
        zecd_v7_raw["version"],
        json!(7),
        "zecd verbose getrawtransaction must decode v7 coinbase version == 7: {zecd_v7_raw}"
    );
    assert_eq!(
        zecd_v7_raw["coinbase"]["blockHeight"],
        json!(nu8_height),
        "zecd verbose getrawtransaction on v7 coinbase must decode coinbase.blockHeight: \
         {zecd_v7_raw}"
    );
    assert!(
        zecd_v7_raw["valuePoolDeltas"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "zecd verbose getrawtransaction on v7 coinbase must include non-empty valuePoolDeltas: \
         {zecd_v7_raw}"
    );
    assert!(
        zecd_v7_raw["vout"]
            .as_array()
            .is_some_and(|v| !v.is_empty()),
        "zecd verbose getrawtransaction on v7 coinbase must include vout entries: {zecd_v7_raw}"
    );
    let zecd_v7_hex = zecd
        .call("getrawtransaction", json!([v7_cb_txid, 0]))
        .await
        .expect("zecd hex getrawtransaction on v7 coinbase")
        .as_str()
        .expect("zecd hex string")
        .to_string();
    assert_eq!(
        zecd_v7_hex, node_v7_hex,
        "zecd raw hex for v7 coinbase must match node byte-for-byte"
    );

    // 7. Shield mature v7 coinbases into Ironwood via `z_shieldcoinbase`.
    let shield_res = zecd
        .call("z_shieldcoinbase", json!(["*", own_orchard_ua, null, 6]))
        .await
        .expect("z_shieldcoinbase on mature v7 coinbases");
    let shielded_utxos = shield_res["shieldingUTXOs"].as_u64().unwrap_or(0);
    assert!(
        shielded_utxos > 0,
        "z_shieldcoinbase must select mature v7 coinbase UTXOs: {shield_res}"
    );
    let shield_opid = shield_res["opid"]
        .as_str()
        .expect("z_shieldcoinbase opid")
        .to_string();
    let shield_txid = await_op_txid(&zecd, &shield_opid).await;
    confirm_tx(&zecd, &zebrad, &shield_txid, 1).await;
    // Age past the default 10-conf untrusted / 3-conf trusted threshold.
    zebrad
        .generate_blocks(12)
        .await
        .expect("age shielded Ironwood note");
    sync_to_tip(&zecd, &zebrad).await;

    let unspent = zecd
        .call("listunspent", json!([1]))
        .await
        .expect("listunspent after v7 coinbase shield");
    assert!(
        unspent
            .as_array()
            .expect("listunspent array")
            .iter()
            .any(|u| u["pool"] == "ironwood"),
        "z_shieldcoinbase under NU8 must produce an ironwood note: {unspent}"
    );

    // 8. v6 Ironwood -> Ironwood send under NU8.
    let recv_orchard_ua = zecd
        .call("getnewaddress", json!(["", "orchard"]))
        .await
        .expect("getnewaddress orchard")
        .as_str()
        .expect("orchard address string")
        .to_string();
    let iw_opid = zecd
        .call(
            "z_sendmany",
            json!([
                own_orchard_ua,
                [{ "address": recv_orchard_ua, "amount": 1.0 }]
            ]),
        )
        .await
        .expect("Ironwood -> Ironwood z_sendmany under NU8")
        .as_str()
        .expect("ironwood opid")
        .to_string();
    let iw_txid = await_op_txid(&zecd, &iw_opid).await;
    confirm_tx(&zecd, &zebrad, &iw_txid, 1).await;

    let iw_raw = zecd
        .call("getrawtransaction", json!([iw_txid, 1]))
        .await
        .expect("getrawtransaction on NU8 Ironwood send");
    assert_eq!(
        iw_raw["version"],
        json!(6),
        "Ironwood send under NU8 must be a v6 transaction: {iw_raw}"
    );
    zebrad
        .generate_blocks(6)
        .await
        .expect("age Ironwood change");
    sync_to_tip(&zecd, &zebrad).await;

    // 9. Transparent sends under NU8: Ironwood -> transparent, then transparent -> Ironwood.
    let recv_taddr = zecd
        .call("getnewaddress", json!(["", "transparent"]))
        .await
        .expect("getnewaddress transparent")
        .as_str()
        .expect("transparent address string")
        .to_string();
    let i2t_opid = zecd
        .call(
            "z_sendmany",
            json!([
                own_orchard_ua,
                [{ "address": recv_taddr, "amount": 0.5 }],
                1,
                null,
                "AllowRevealedRecipients"
            ]),
        )
        .await
        .expect("Ironwood -> transparent z_sendmany under NU8")
        .as_str()
        .expect("i2t opid")
        .to_string();
    let i2t_txid = await_op_txid(&zecd, &i2t_opid).await;
    confirm_tx(&zecd, &zebrad, &i2t_txid, 1).await;
    zebrad
        .generate_blocks(12)
        .await
        .expect("age transparent receive");
    sync_to_tip(&zecd, &zebrad).await;

    let unspent_t = zecd
        .call("listunspent", json!([1]))
        .await
        .expect("listunspent after Ironwood -> transparent");
    assert!(
        unspent_t
            .as_array()
            .expect("listunspent array")
            .iter()
            .any(|u| u["pool"] == "transparent" && u["address"] == recv_taddr),
        "transparent receive under NU8 must appear in listunspent: {unspent_t}"
    );

    // 10a. ZIP 219 Sapling deposit rejection from transparent under NU8: check BEFORE spending
    //      `recv_taddr`'s 0.5 ZEC UTXO so the wallet genuinely has transparent funds available.
    let sapling_ua = zecd
        .call("getnewaddress", json!(["", "sapling"]))
        .await
        .expect("getnewaddress sapling")
        .as_str()
        .expect("sapling address string")
        .to_string();
    let t_err = expect_sendmany_rejected(
        &zecd,
        json!([
            recv_taddr,
            [{ "address": sapling_ua, "amount": 0.1 }],
            1,
            null,
            "AllowFullyTransparent"
        ]),
        "transparent -> Sapling deposit under NU8",
    )
    .await;
    eprintln!("ZIP 219 transparent -> Sapling deposit rejected as expected: {t_err}");
    assert!(
        t_err.contains("ZIP 219") || t_err.contains("Sapling"),
        "expected ZIP 219 Sapling deposit rejection, got: {t_err}"
    );

    let t2i_opid = zecd
        .call(
            "z_sendmany",
            json!([
                recv_taddr,
                [{ "address": recv_orchard_ua, "amount": 0.25 }],
                1,
                null,
                "AllowFullyTransparent"
            ]),
        )
        .await
        .expect("transparent -> Ironwood z_sendmany under NU8")
        .as_str()
        .expect("t2i opid")
        .to_string();
    let t2i_txid = await_op_txid(&zecd, &t2i_opid).await;
    confirm_tx(&zecd, &zebrad, &t2i_txid, 1).await;
    let t2i_raw = zecd
        .call("getrawtransaction", json!([t2i_txid, 1]))
        .await
        .expect("getrawtransaction on NU8 t->Ironwood send");
    assert_eq!(
        t2i_raw["version"],
        json!(6),
        "transparent -> Ironwood send under NU8 must be v6: {t2i_raw}"
    );

    // 10b. ZIP 219 Sapling deposit rejection from Ironwood under NU8.
    let iw_err = expect_sendmany_rejected(
        &zecd,
        json!([
            own_orchard_ua,
            [{ "address": sapling_ua, "amount": 0.1 }],
            1,
            null,
            "AllowRevealedAmounts"
        ]),
        "Ironwood -> Sapling deposit under NU8",
    )
    .await;
    eprintln!("ZIP 219 Ironwood -> Sapling deposit rejected as expected: {iw_err}");
    assert!(
        iw_err.contains("ZIP 219") || iw_err.contains("Sapling"),
        "expected ZIP 219 Sapling deposit rejection, got: {iw_err}"
    );
}

#[tokio::test]
async fn regtest_nu8_zip219_sapling_closure_and_drain() {
    let _serial = SERIAL.lock().await;
    let Some(node_bin) = resolve_node_bin() else {
        eprintln!(
            "SKIP regtest_nu8_zip219_sapling_closure_and_drain: set {} to run the NU8 ZIP 219 \
             Sapling drain e2e. The harness still compiled.",
            RegtestNode::from_env().bin_env()
        );
        return;
    };

    std::env::set_var(
        "ZECD_REGTEST_NU63_HEIGHT",
        NU6_3_ACTIVATION_HEIGHT.to_string(),
    );
    std::env::set_var("ZECD_REGTEST_NU7_HEIGHT", NU7_HEIGHT.to_string());
    std::env::set_var("ZECD_REGTEST_NU8_HEIGHT", NU8_LATE_HEIGHT.to_string());

    // 1. Bring up a funded chain with NU8 activating late (height 200), using the built zecd as
    //    funder so both daemons understand NU8 and v7 coinbases once the chain crosses 200.
    let (zebrad, funder) = start_funded_chain_live_with_schedule(
        &node_bin,
        &zecd_bin(),
        NU6_3_ACTIVATION_HEIGHT,
        Some(NU7_HEIGHT),
        Some(NU8_LATE_HEIGHT),
    )
    .await
    .expect("bring up funded chain with late NU8 activation");
    assert!(
        zebra_tip(&zebrad).await < u64::from(NU8_LATE_HEIGHT),
        "funded bring-up must finish before NU8 activates at {NU8_LATE_HEIGHT}"
    );

    // 2. Start zecd with both Sapling and Orchard enabled.
    let mut cfg = ZecdConfig::new(zebrad.rpc_port, pick_port().expect("pick zecd rpc port"));
    cfg.pools = Some((
        vec!["sapling".into(), "orchard".into()],
        vec!["sapling".into(), "orchard".into()],
    ));
    cfg.privacy_policy = Some("AllowRevealedAmounts".to_string());
    let _zecd_lwd = attach_backend(&mut cfg, zebrad.rpc_port)
        .await
        .expect("attach backend");
    let zecd = Zecd::start(&cfg)
        .await
        .expect("start zecd with sapling+orchard");

    let sapling_ua = zecd
        .call("getnewaddress", json!(["", "sapling"]))
        .await
        .expect("getnewaddress sapling")
        .as_str()
        .expect("sapling UA string")
        .to_string();
    let orchard_ua = zecd
        .call("getnewaddress", json!(["", "orchard"]))
        .await
        .expect("getnewaddress orchard")
        .as_str()
        .expect("orchard UA string")
        .to_string();

    // 3. Fund zecd's Sapling receiver BEFORE NU8 activates (height < 200).
    funder
        .send(&sapling_ua, FUND_ZATOSHIS)
        .await
        .expect("fund zecd Sapling receiver under NU7");
    zebrad
        .generate_blocks(6)
        .await
        .expect("confirm pre-NU8 Sapling funding");
    assert!(
        zebra_tip(&zebrad).await < u64::from(NU8_LATE_HEIGHT),
        "Sapling funding must confirm before NU8 activates at {NU8_LATE_HEIGHT}"
    );
    sync_to_tip(&zecd, &zebrad).await;

    // Verify zecd holds ONLY a Sapling note and NO Ironwood note prior to NU8.
    let pre_unspent = zecd
        .call("listunspent", json!([1]))
        .await
        .expect("listunspent pre-NU8");
    let pre_arr = pre_unspent.as_array().expect("listunspent array");
    assert!(
        pre_arr.iter().any(|u| u["pool"] == "sapling"),
        "wallet must hold a Sapling note before NU8: {pre_unspent}"
    );
    assert!(
        !pre_arr.iter().any(|u| u["pool"] == "ironwood"),
        "wallet must not hold any Ironwood note before draining Sapling: {pre_unspent}"
    );

    // 4. Cross NU8 activation height (200) with enough margin that the Sapling note is well past
    //    10 confirmations and NU8 is active.
    let now = zebra_tip(&zebrad).await;
    let to_mine = u32::try_from(u64::from(NU8_LATE_HEIGHT) + 12 - now).expect("blocks to NU8");
    zebrad
        .generate_blocks(to_mine)
        .await
        .expect("mine across NU8 activation");
    sync_to_tip(&zecd, &zebrad).await;
    funder
        .sync(&zebrad)
        .await
        .expect("funder sync past NU8 activation");

    let bci = zecd
        .call("getblockchaininfo", json!([]))
        .await
        .expect("getblockchaininfo post-NU8");
    assert_eq!(
        bci["upgrades"][NU8_BRANCH_ID_HEX]["status"],
        json!("active"),
        "NU8 must be active past height {NU8_LATE_HEIGHT}: {bci}"
    );

    // 5. ZIP 219 Sapling deposit rejection post-NU8:
    //    External Ironwood -> Sapling deposit from the funder must fail (ZIP 219 forbids funding
    //    Sapling outputs from external pools post-NU8).
    let ext_err = funder
        .send(&sapling_ua, FUND_ZATOSHIS / 2)
        .await
        .expect_err("external funder deposit to Sapling must be rejected post-NU8");
    eprintln!("ZIP 219 funder->Sapling rejected: {ext_err:#}");

    // 6. ZIP 219 Sapling drain to Ironwood post-NU8:
    //    Spend part of the 1 ZEC Sapling note (0.4 ZEC) to an Orchard/Ironwood receiver. Under
    //    ZIP 219 no Sapling output (not even change!) may be created, so both the payment AND the
    //    change must land in Ironwood, leaving ZERO Sapling notes in `listunspent`.
    let drain_opid = zecd
        .call(
            "z_sendmany",
            json!([
                sapling_ua,
                [{ "address": orchard_ua, "amount": 0.4 }],
                1,
                null,
                "AllowRevealedAmounts"
            ]),
        )
        .await
        .expect("Sapling -> Ironwood drain z_sendmany post-NU8")
        .as_str()
        .expect("drain opid")
        .to_string();
    let drain_txid = await_op_txid(&zecd, &drain_opid).await;
    confirm_tx(&zecd, &zebrad, &drain_txid, 1).await;

    let drain_raw = zecd
        .call("getrawtransaction", json!([drain_txid, 1]))
        .await
        .expect("getrawtransaction on post-NU8 Sapling drain");
    assert_eq!(
        drain_raw["version"],
        json!(6),
        "Sapling -> Ironwood drain under NU8 must be v6: {drain_raw}"
    );

    zebrad
        .generate_blocks(6)
        .await
        .expect("confirm Sapling drain");
    sync_to_tip(&zecd, &zebrad).await;

    let deadline = Instant::now() + SYNC_TIMEOUT;
    let post_unspent = loop {
        let u = zecd
            .call("listunspent", json!([1]))
            .await
            .expect("listunspent post-drain");
        let arr = u.as_array().expect("listunspent array");
        if arr.iter().any(|n| n["pool"] == "ironwood") {
            break u;
        }
        assert!(
            Instant::now() < deadline,
            "drained Ironwood note never appeared in listunspent: {u}"
        );
        sync_to_tip(&zecd, &zebrad).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
    };

    let post_arr = post_unspent.as_array().expect("listunspent array");
    assert!(
        !post_arr.iter().any(|u| u["pool"] == "sapling"),
        "ZIP 219 post-NU8 Sapling drain must leave ZERO Sapling notes (no Sapling change): \
         {post_unspent}"
    );
    assert!(
        post_arr.iter().any(|u| u["pool"] == "ironwood"),
        "post-NU8 Sapling drain must produce Ironwood note(s): {post_unspent}"
    );
    let total_ironwood_zec: f64 = post_arr
        .iter()
        .filter(|u| u["pool"] == "ironwood")
        .filter_map(|u| u["amount"].as_f64())
        .sum();
    assert!(
        total_ironwood_zec > 0.99 && total_ironwood_zec < 1.0,
        "full 1 ZEC Sapling note minus fee must land in Ironwood (got {total_ironwood_zec} ZEC): \
         {post_unspent}"
    );
}
