"""Stage features: port of notebooks/04_features.ipynb (r5_level version with group trend features).

`FeatureBuilder` holds what the notebook kept as globals (series universe, history matrices,
category codes, seasonal indices, event, macro and lifecycle arrays); its methods are the
notebook functions with the same logic. `run(paths)` builds the tables, runs `self_checks`
(the notebook's test_leakage, test_recompute, test_profile and test_tables cells) and writes:

data/processed/features_train.parquet, features_test.parquet, features_pc_uplift.parquet,
cold_start_base.csv, reports/features/feature_dictionary.csv and origin_summary.csv.
"""
import gc
import time
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import io
from .quality import Checks

FIRST_MONTH = pd.Timestamp("2019-01-01")
LAST_MONTH = pd.Timestamp("2026-10-01")
END = pd.Timestamp("2028-05-01")
H = 19
SERIES = ["SKU_ID", "Region"]
KEY = ["Date", "SKU_ID", "Region"]


def month_index(dates):
    return (dates.dt.year - 2019) * 12 + dates.dt.month - 1


def ts_mi(ts):
    return (ts.year - 2019) * 12 + ts.month - 1


LAST_MI, END_MI = ts_mi(LAST_MONTH), ts_mi(END)
M, M_ALL = LAST_MI + 1, END_MI + 1
MONTHS = pd.date_range(FIRST_MONTH, END, freq="MS")

# forecast design: quarter-end origins 2021-06 to 2026-09, test origin 2026-10
ORIGINS = list(range(ts_mi(pd.Timestamp("2021-06-01")), LAST_MI, 3))
TEST_ORIGIN = LAST_MI
BACKTEST = [ts_mi(pd.Timestamp(d)) for d in ["2023-03-01", "2023-09-01", "2024-03-01"]]
HOLDOUT = ts_mi(pd.Timestamp("2025-03-01"))
if (LAST_MI, END_MI, len(MONTHS)) != (93, 112, 113) or len(ORIGINS) != 22 or MONTHS[ORIGINS[-1]] != pd.Timestamp("2026-09-01"):
    raise RuntimeError("forecast design constants are inconsistent")

PC_UPLIFT = 1.28
W13 = np.r_[0.5, np.ones(11), 0.5] / 12
K_SHRINK = 2
EXCL_RATIO = set(range(ts_mi(pd.Timestamp("2019-09-01")), ts_mi(pd.Timestamp("2021-02-01")) + 1)) | \
    {ts_mi(pd.Timestamp(d)) for d in ["2022-11-01", "2022-12-01", "2023-01-01"]}

HIST_NUM = ["lag_0", "lag_1", "lag_2", "lag_5", "lag_11", "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_mean_24",
            "roll_median_6", "roll_median_12", "roll_std_12", "roll_max_12", "n_known_12", "nz_mean_12", "ewma_03",
            "momentum_3_12", "yoy_12", "Total_Demand", "Last12_Demand", "series_age", "has_history",
            "zero_share_24", "ADI_24", "CV2_24", "Order_Cycle_24", "months_since_last_order", "dormant"]
INT8 = ["has_history", "dormant", "phase_on", "na_retooling", "eu_shutdown", "orion_na_shutdown", "helios_india_line2",
        "nexon_strike", "red_sea_export", "prebuy", "post_prebuy_dip", "price_announce_large", "after_eol", "is_successor",
        "is_predecessor", "pred_taper", "month", "quarter", "family_lead_sign"]
GT_COLS = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
MACRO_COLS = ["pmi_d12_lag2", "pmi_d12_lag3", "nvo_d12_lag2", "nvo_d12_lag3", "autoprod_yoy_lag2", "autoprod_yoy_lag3",
              "util_d12_lag0", "util_d12_lag1", "util_d12_lag2", "ev_index", "ev_index_d12"]
TARGETS = ["y", "y_pc_uplift", "w_train", "w_train_pc", "Is_PC_target"]

GROUPS = {
    "key": ["Origin", "Date", "SKU_ID", "Region", "h"],
    "target": ["y", "y_pc_uplift", "w_train", "w_train_pc", "Is_PC_target"],
    "static": ["Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application", "Sales_Channel", "Customer_Name"],
    "history": ["lag_0", "lag_1", "lag_2", "lag_5", "lag_11", "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_mean_24",
                "roll_median_6", "roll_median_12", "roll_std_12", "roll_max_12", "n_known_12", "nz_mean_12", "ewma_03",
                "momentum_3_12", "yoy_12", "Total_Demand", "Last12_Demand", "series_age", "has_history", "months_since_customer_switch"],
    "intermittency": ["zero_share_24", "ADI_24", "CV2_24", "SB_Class_24", "Order_Cycle_24", "months_since_last_order", "dormant",
                      "months_from_last_order_t", "phase_on"],
    "seasonal": ["si_region_t", "si_famreg_t", "level_si_12", "level_si_3", "y_same_month", "y_same_month_mean2"],
    "calendar": ["month", "quarter", "year"],
    "event": ["ramadan_share", "lny_share", "na_retooling", "eu_shutdown", "orion_na_shutdown", "helios_india_line2", "nexon_strike",
              "red_sea_export", "prebuy", "post_prebuy_dip", "price_change_pct", "price_announce_large", "months_since_region_entry"],
    "macro": MACRO_COLS + ["family_lead_macro", "family_lead_sign"],
    "lifecycle": ["months_since_launch", "months_to_eol", "after_eol", "is_successor", "is_predecessor", "pred_sku_level",
                  "months_since_successor_launch", "pred_taper", "frc_total_12", "frc_share", "cold_split_share"],
    "group_trend": GT_COLS,
}
FEATURES = [c for g, cols in GROUPS.items() if g not in ("key", "target") for c in cols]
PC_COLS = GROUPS["history"] + GROUPS["intermittency"] + ["level_si_12", "level_si_3", "y_same_month", "y_same_month_mean2",
                                                          "pred_sku_level", "frc_total_12", "frc_share", "cold_split_share"] + \
    [c for c in GROUPS["group_trend"] if c != "reg_trend_12_24"]


def nz_div(a, b):
    return np.where((b > 0) & np.isfinite(b), a / b, np.nan)


def codes(values, cats):
    return pd.Categorical(values, categories=cats).codes.astype(np.int16)


def date_mi(s):
    return np.where(s.notna(), (s.dt.year - 2019) * 12 + s.dt.month - 1, np.nan)


class FeatureBuilder:
    """Feature context at all origins. Built from the cleaned and EDA tables (the notebook's load to lifecycle cells)."""

    def __init__(self, cm, sp, sku, macro, ev, ev_month, test, best_lag, checks=None):
        checks = checks if checks is not None else Checks("features")
        self.checks = checks
        # load
        cm = cm.sort_values(SERIES + ["Date"]).reset_index(drop=True)
        macro = macro.sort_values("Date").reset_index(drop=True)
        ev_month = ev_month.copy()
        test = test.copy()
        cm["mi"] = month_index(cm["Date"])
        test["mi"] = month_index(test["Date"])
        macro["mi"] = month_index(macro["Date"])
        ev_month["mi"] = month_index(ev_month["Date"])
        checks.check("load: macro covers 2019-01 to 2028-05 without gaps", (macro["mi"].to_numpy() == np.arange(M_ALL)).all()
                     if len(macro) == M_ALL else False, len(macro), M_ALL)

        # targets
        cm["y"] = cm["Units_Demand"]
        cm.loc[cm["Likely_Zero_Order"], "y"] = 0.0
        known = cm["y"].notna()
        hide_base = cm["Is_COVID"] | cm["Is_One_Off_Order"]
        hide = hide_base | cm["Possible_Constraint"]
        cm["y_hist"] = cm["y"].where(~hide)
        cm["y_hist_pc"] = cm["y"].where(~hide_base)
        cm.loc[cm["Possible_Constraint"], "y_hist_pc"] = cm.loc[cm["Possible_Constraint"], "y_hist_pc"] * PC_UPLIFT
        cm["y_pc_uplift"] = np.where(cm["Possible_Constraint"], cm["y"] * PC_UPLIFT, cm["y"])
        cm["w_train"] = (known & ~hide).astype("int8")
        cm["w_train_pc"] = (known & ~hide_base).astype("int8")

        # matrices
        univ = sp[SERIES + ["Has_History", "First_Date"]].sort_values(SERIES).reset_index(drop=True)
        univ = univ.merge(sku[["SKU_ID", "Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application",
                               "Launch_Date", "EOL_Date", "Replaces_SKU"]], on="SKU_ID", how="left", validate="many_to_one")
        NS = len(univ)
        univ["sidx"] = np.arange(NS)
        cm = cm.merge(univ[SERIES + ["sidx"]], on=SERIES, how="left", validate="many_to_one")
        checks.check("matrices: every clean_monthly series in series_profile", cm["sidx"].notna().all(),
                     int(cm["sidx"].isna().sum()), 0)
        r_, c_ = cm["sidx"].to_numpy(), cm["mi"].to_numpy()

        def to_mat(col):
            A = np.full((NS, M), np.nan)
            A[r_, c_] = cm[col].to_numpy(dtype=float)
            return A

        self.Yt, self.Yh, self.Yh_pc = to_mat("y"), to_mat("y_hist"), to_mat("y_hist_pc")
        G = np.zeros((NS, M), bool); G[r_, c_] = True
        PCm = np.zeros((NS, M), bool); PCm[r_, c_] = cm["Possible_Constraint"].to_numpy()
        Wm = np.zeros((NS, M), np.int8); Wm[r_, c_] = cm["w_train"].to_numpy()
        Wpcm = np.zeros((NS, M), np.int8); Wpcm[r_, c_] = cm["w_train_pc"].to_numpy()
        self.G, self.PCm, self.Wm, self.Wpcm = G, PCm, Wm, Wpcm

        CATS = {
            "SKU_ID": sorted(univ["SKU_ID"].unique()), "Region": sorted(univ["Region"].unique()),
            "Product_Family": sorted(univ["Product_Family"].unique()), "Business_Unit": sorted(univ["Business_Unit"].unique()),
            "Size_Class": sorted(univ["Size_Class"].unique()), "Powertrain_Application": sorted(univ["Powertrain_Application"].unique()),
            "Customer_Name": sorted(set(cm["Customer_Name"]) | set(test["Customer_Name"])),
            "Sales_Channel": sorted(set(cm["Sales_Channel"]) | set(test["Sales_Channel"])),
            "SB_Class_24": ["smooth", "erratic", "intermittent", "lumpy", "too_few_orders", "no_history"],
        }
        STATIC = {c: codes(univ[c], CATS[c]) for c in ["SKU_ID", "Region", "Product_Family", "Business_Unit", "Size_Class",
                                                       "Powertrain_Application"]}
        reg_id, fam_id = STATIC["Region"].astype(int), STATIC["Product_Family"].astype(int)
        NREG, NFAM = len(CATS["Region"]), len(CATS["Product_Family"])
        fr_id = fam_id * NREG + reg_id

        # customer per month (forward filled), cold-start series from test.csv
        cust_codes = np.full((NS, M), np.nan)
        cust_codes[r_, c_] = codes(cm["Customer_Name"], CATS["Customer_Name"])
        tfirst = test.groupby(SERIES)[["Customer_Name", "Sales_Channel"]].first().reset_index()
        cold_idx = univ.loc[~univ["Has_History"], SERIES].merge(univ[SERIES + ["sidx"]]).merge(tfirst, on=SERIES)
        cust_codes[cold_idx["sidx"].to_numpy(), :] = codes(cold_idx["Customer_Name"], CATS["Customer_Name"])[:, None]
        cust_mat = pd.DataFrame(cust_codes).ffill(axis=1).bfill(axis=1).to_numpy().astype(np.int16)
        n_chan = int(cm.groupby("sidx")["Sales_Channel"].nunique().max())
        checks.check("matrices: one channel per series", n_chan == 1, n_chan, 1)
        chan = cm.groupby("sidx")["Sales_Channel"].last()
        chan_ser = pd.Series(index=np.arange(NS), dtype=object)
        chan_ser.loc[chan.index] = chan.to_numpy()
        chan_ser.loc[cold_idx["sidx"].to_numpy()] = cold_idx["Sales_Channel"].to_numpy()
        chan_id = codes(chan_ser.to_numpy(), CATS["Sales_Channel"]).astype(int)
        STATIC["Sales_Channel"] = chan_id.astype(np.int16)
        checks.check("matrices: channel and customer codes defined", bool((chan_id >= 0).all() and (cust_mat >= 0).all()),
                     int((chan_id < 0).sum() + (cust_mat < 0).sum()), 0)

        self.cm, self.sp, self.sku, self.macro, self.ev, self.ev_month, self.test = cm, sp, sku, macro, ev, ev_month, test
        self.univ, self.NS, self.CATS, self.STATIC = univ, NS, CATS, STATIC
        self.reg_id, self.fam_id, self.NREG, self.NFAM, self.fr_id = reg_id, fam_id, NREG, NFAM, fr_id
        self.cust_mat, self.chan_id = cust_mat, chan_id
        self.launch_mi, self.eol_mi, self.first_mi = date_mi(univ["Launch_Date"]), date_mi(univ["EOL_Date"]), date_mi(univ["First_Date"])
        self.sku_code = STATIC["SKU_ID"].astype(int)
        self.NSKU = len(CATS["SKU_ID"])
        self.hist = univ["Has_History"].to_numpy()
        self.ela = (univ["Product_Family"] == "Electrical Assemblies").to_numpy()

        # customer switch
        cs = cm[["sidx", "mi", "Customer_Name"]].copy()
        cs["prev"] = cs.groupby("sidx")["Customer_Name"].shift(1)
        sw = cs[cs["prev"].notna() & (cs["Customer_Name"] != cs["prev"])]
        last_sw = sw.groupby("sidx")["mi"].max()
        switch_mi = np.full(NS, np.nan)
        switch_mi[last_sw.index.to_numpy()] = last_sw.to_numpy()
        self.switch_mi = switch_mi

        # group trend helpers
        self.GT_IDS = {"fr": (fr_id, NFAM * NREG), "fam": (fam_id, NFAM), "reg": (reg_id, NREG)}
        self.GT_H = {g: np.eye(n)[ids].T for g, (ids, n) in self.GT_IDS.items()}

        # seasonal
        self.H_REG = np.eye(NREG)[reg_id].T
        self.H_FR = np.eye(NFAM * NREG)[fr_id].T
        self.SI = {o: self.seasonal_at(self.Yt, o) for o in ORIGINS + [TEST_ORIGIN]}

        self._init_events()
        self._init_macro(best_lag)
        self._init_lifecycle()

    # ------------------------------------------------------------------
    def _init_events(self):
        ev, ev_month, CATS = self.ev, self.ev_month, self.CATS
        ev_month["Description"] = ev_month["Event_ID"].map(ev.set_index("Event_ID")["Description"])

        def share_by_month(mask):
            a = np.zeros(M_ALL)
            s = ev_month[mask & (ev_month["mi"] < M_ALL)]
            np.add.at(a, s["mi"].to_numpy(), s["Share_Of_Month_Active"].to_numpy())
            return a

        hol = ev_month["Event_Type"] == "Holiday"
        self.RAMADAN = share_by_month(hol & ev_month["Description"].str.contains("Ramadan"))
        self.LNY = share_by_month(hol & ev_month["Description"].str.contains("Lunar New Year"))
        self.NA_RET = (share_by_month(hol & (ev_month["Scope_Region"] == "North America")) > 0).astype(float)
        self.EU_SHUT = (share_by_month(hol & (ev_month["Scope_Region"] == "Europe")) > 0).astype(float)

        def scoped(eid):
            e = ev_month[ev_month["Event_ID"] == eid]
            a = np.zeros(M_ALL)
            a[e["mi"][e["mi"] < M_ALL].to_numpy()] = 1.0
            return a, e["Scope_Customer"].iloc[0], e["Scope_Region"].iloc[0]

        self.CUST_EVENTS = {"orion_na_shutdown": scoped("EV-062"), "helios_india_line2": scoped("EV-052"),
                            "nexon_strike": scoped("EV-038")}
        self.RED_SEA = scoped("EV-039")[0]
        self.RED_SEA_REGIONS = [CATS["Region"].index(r) for r in ["Europe", "Middle East & Africa"]]
        self.EXPORT = CATS["Sales_Channel"].index("Export")
        PRICE = np.zeros(M_ALL)
        pr = ev[ev["Event_Type"] == "Price Change"].copy()
        pr["pct"] = pr["Description"].str.extract(r"about ([\d.]+)% effective 1 January")[0].astype(float)
        for r in pr.dropna(subset=["pct"]).itertuples():
            PRICE[ts_mi(r.Start_Date)] = r.pct
        self.PRICE = PRICE
        ANNOUNCE = np.zeros(M_ALL)
        ANNOUNCE[[ts_mi(d) for d in ev.loc[ev["Event_Type"] == "Announcement", "Start_Date"]]] = 1.0
        self.ANNOUNCE = ANNOUNCE
        PREBUY, DIP = np.zeros(M_ALL), np.zeros(M_ALL)
        PREBUY[[ts_mi(pd.Timestamp("2022-11-01")), ts_mi(pd.Timestamp("2022-12-01"))]] = 1.0
        DIP[ts_mi(pd.Timestamp("2023-01-01"))] = 1.0
        self.PREBUY, self.DIP = PREBUY, DIP
        ENTRY = np.zeros(self.NREG)
        ENTRY[CATS["Region"].index("Middle East & Africa")] = ts_mi(ev.loc[ev["Event_ID"] == "EV-024", "Start_Date"].iloc[0])
        self.ENTRY = ENTRY
        self.MEA, self.APAC, self.NA, self.EU = [CATS["Region"].index(r) for r in
                                                ["Middle East & Africa", "Asia Pacific", "North America", "Europe"]]

    def _init_macro(self, best_lag):
        mx = self.macro.set_index("mi")
        D12 = mx.drop(columns=["Date", "Year", "Month"]).diff(12)
        D12["Auto_Production_YoY_Pct"] = mx["Auto_Production_YoY_Pct"]

        def lagged(col, k):
            a = np.full(M_ALL, np.nan)
            a[k:] = D12[col].to_numpy()[:M_ALL - k]
            return a

        MACRO = {}
        for short, col in [("pmi_d12", "ISM_Manufacturing_PMI"), ("nvo_d12", "New_Vehicle_Orders_Index"),
                           ("autoprod_yoy", "Auto_Production_YoY_Pct")]:
            for k in [2, 3]:
                MACRO[f"{short}_lag{k}"] = lagged(col, k)
        for k in [0, 1, 2]:
            MACRO[f"util_d12_lag{k}"] = lagged("Industrial_Util_Rate_Pct", k)
        MACRO["ev_index"] = mx["EV_Adoption_Index"].to_numpy()
        MACRO["ev_index_d12"] = lagged("EV_Adoption_Index", 0)
        assert list(MACRO) == MACRO_COLS
        lead = best_lag[best_lag["Survives"] & (best_lag["Best_Lag_ExCOVID"] >= 1)].copy()
        lead = lead.loc[lead.groupby("Product_Family")["Corr_ExCOVID"].apply(lambda s: s.abs().idxmax())]
        LEAD_VAL = np.full((self.NFAM, M_ALL), np.nan)
        LEAD_SIGN = np.zeros(self.NFAM)
        for r in lead.itertuples():
            fi = self.CATS["Product_Family"].index(r.Product_Family)
            LEAD_VAL[fi] = lagged(r.Indicator, int(r.Best_Lag_ExCOVID))
            LEAD_SIGN[fi] = np.sign(r.Corr_ExCOVID)
        self.MACRO, self.LEAD_VAL, self.LEAD_SIGN = MACRO, LEAD_VAL, LEAD_SIGN

    def _init_lifecycle(self):
        univ, CATS = self.univ, self.CATS
        self.H_SKU = np.eye(self.NSKU)[self.sku_code].T
        self.pred_code = np.where(univ["Replaces_SKU"].notna(), codes(univ["Replaces_SKU"].fillna("x"), CATS["SKU_ID"]), -1).astype(int)
        succ_of = univ.loc[univ["Replaces_SKU"].notna()].groupby("Replaces_SKU")["Launch_Date"].first()
        self.succ_launch_mi = date_mi(univ["SKU_ID"].map(succ_of))
        self.is_pred = univ["SKU_ID"].isin(succ_of.index).to_numpy()
        self.launch_ref = np.where(univ["Launch_Date"] >= FIRST_MONTH, self.launch_mi, self.first_mi)
        self.frc_id = pd.factorize(pd.Series(self.fam_id * 100 + self.reg_id * 10 + self.chan_id))[0]

    # ------------------------------------------------------------------
    # history features at the origin
    def hist_features(self, Y, o):
        NS, switch_mi = self.NS, self.switch_mi
        Yo = Y[:, :o + 1]
        cols = np.arange(o + 1)
        Ylev = Yo.copy()
        sw_on = np.nan_to_num(switch_mi, nan=1e9) <= o
        Ylev[sw_on[:, None] & (cols[None, :] < np.nan_to_num(switch_mi, nan=0)[:, None])] = np.nan
        win = lambda A, k: A[:, max(0, o - k + 1):o + 1]
        f = {}
        for k in [0, 1, 2, 5, 11]:
            f[f"lag_{k}"] = Ylev[:, o - k]
        for k in [3, 6, 12, 24]:
            f[f"roll_mean_{k}"] = np.nanmean(win(Ylev, k), 1)
        f["roll_median_6"] = np.nanmedian(win(Ylev, 6), 1)
        f["roll_median_12"] = np.nanmedian(win(Ylev, 12), 1)
        f["roll_std_12"] = np.nanstd(win(Ylev, 12), 1)
        f["roll_max_12"] = np.nanmax(win(Ylev, 12), 1)
        f["n_known_12"] = (~np.isnan(win(Ylev, 12))).sum(1).astype(float)
        w12 = win(Ylev, 12)
        f["nz_mean_12"] = np.nanmean(np.where(w12 > 0, w12, np.nan), 1)
        lvl = np.full(NS, np.nan)
        for m in range(o + 1):
            x = Ylev[:, m]
            k = ~np.isnan(x)
            lvl = np.where(k & np.isnan(lvl), x, np.where(k, 0.3 * x + 0.7 * lvl, lvl))
        f["ewma_03"] = lvl
        f["momentum_3_12"] = nz_div(f["roll_mean_3"], f["roll_mean_12"])
        f["yoy_12"] = nz_div(f["roll_mean_12"], np.nanmean(Ylev[:, o - 23:o - 11], 1))
        # intermittency on the last 24 months, from the first order month in the window
        W = Yo[:, o - 23:o + 1]
        kn, pos = ~np.isnan(W), np.nan_to_num(W) > 0
        c24 = np.arange(24)
        any_pos = pos.any(1)
        fp = np.where(any_pos, pos.argmax(1), 24)
        valid = kn & (c24[None, :] >= fp[:, None])
        n, nz = valid.sum(1), pos.sum(1)
        f["zero_share_24"] = np.where(n > 0, 1 - nz / np.maximum(n, 1), np.where(kn.any(1), 1.0, np.nan))
        f["ADI_24"] = nz_div(n.astype(float), nz.astype(float))
        pv = np.where(pos, W, np.nan)
        f["CV2_24"] = (np.nanstd(pv, 1) / np.nanmean(pv, 1)) ** 2
        adi, cv2 = f["ADI_24"], f["CV2_24"]
        ever_known = (~np.isnan(Yo)).any(1)
        sb = np.select([~ever_known, nz < 2, (adi < 1.32) & (cv2 < 0.49), adi < 1.32, cv2 < 0.49], [5, 4, 0, 1, 2], 3)
        f["SB_Class_24"] = sb
        pidx = np.where(pos, c24[None, :], -1)
        prevp = np.concatenate([np.full((NS, 1), -1), np.maximum.accumulate(pidx, 1)[:, :-1]], 1)
        gap = np.where(pos & (prevp >= 0), c24[None, :] - prevp, 0)
        cnt = np.zeros((NS, 25))
        rr, cc = np.nonzero(gap)
        np.add.at(cnt, (rr, gap[rr, cc]), 1)
        f["Order_Cycle_24"] = np.where(nz >= 2, np.clip(cnt[:, 1:].argmax(1) + 1, 1, 12), np.nan)
        # full history to the origin
        posf = np.nan_to_num(Yo) > 0
        last = np.where(posf.any(1), o - posf[:, ::-1].argmax(1), np.nan)
        f["last_order_mi"] = last
        f["months_since_last_order"] = o - last
        f["dormant"] = (np.nan_to_num(f["months_since_last_order"], nan=-1) >= 6).astype(float)
        knf = ~np.isnan(Yo)
        has = knf.any(1)
        f["has_history"] = has.astype(float)
        f["Total_Demand"] = np.where(has, np.nansum(Yo, 1), np.nan)
        f["Last12_Demand"] = np.where(has, np.nansum(win(Yo, 12), 1), np.nan)
        f["series_age"] = np.where(has, o - knf.argmax(1), np.nan)
        f["Ylev"] = Ylev
        return f

    # ------------------------------------------------------------------
    # group level and trend features
    def group_totals(self, Y, Hg, a, b):
        """Coverage-scaled monthly totals per group for months a..b (group x month)."""
        Ys, Gs = Y[:, a:b + 1], self.G[:, a:b + 1]
        kn = ~np.isnan(Ys) & Gs
        tot, cells, known_ = Hg @ np.where(kn, Ys, 0.0), Hg @ Gs, Hg @ kn
        return np.where(known_ > 0, tot * cells / np.maximum(known_, 1), np.nan)

    def group_features(self, Y, o, hf):
        fr_id, NFAM, NREG = self.fr_id, self.NFAM, self.NREG
        f = {}
        for g, (ids, _) in self.GT_IDS.items():
            ys = self.group_totals(Y, self.GT_H[g], o - 23, o)
            m12, m24 = np.nanmean(ys[:, 12:], 1), np.nanmean(ys, 1)
            if g == "fr":
                f["fr_level_12"] = m12[ids]
            # a group with no known month in o-23..o-12 has m12 == m24, which would read as a flat 1.0
            old_known = np.isfinite(ys[:, :12]).any(1)
            f[f"{g}_trend_12_24"] = np.where(old_known, nz_div(m12, m24), np.nan)[ids]
        W = Y[:, o - 23:o + 1]
        s_prev = np.where((~np.isnan(W[:, :12])).any(1), np.nansum(W[:, :12], 1), np.nan)
        g12 = np.bincount(fr_id, weights=np.nansum(W[:, 12:], 1), minlength=NFAM * NREG)[fr_id]
        g_prev = np.bincount(fr_id, weights=np.nan_to_num(s_prev), minlength=NFAM * NREG)[fr_id]
        share = np.where((hf["has_history"] > 0) & (g12 > 0), hf["Last12_Demand"] / g12, np.nan)
        share_prev = np.where(np.isfinite(s_prev) & (g_prev > 0), s_prev / g_prev, np.nan)
        f["fr_share_12"] = share
        f["fr_share_change"] = nz_div(share, share_prev)
        return f

    # ------------------------------------------------------------------
    # seasonal indices recomputed at each origin
    def ratio_index(self, Yt_, o, Hg):
        Ys, Gs = Yt_[:, :o + 1], self.G[:, :o + 1]
        kn = ~np.isnan(Ys) & Gs
        tot, cells, known_ = Hg @ np.where(kn, Ys, 0.0), Hg @ Gs, Hg @ kn
        ys = np.where(known_ > 0, tot * cells / np.maximum(known_, 1), np.nan)
        ratio = np.full(ys.shape, np.nan)
        if o + 1 >= 13:
            ma = sliding_window_view(ys, 13, axis=1) @ W13
            ratio[:, 6:o - 5] = np.where(ma > 0, ys[:, 6:o - 5] / ma, np.nan)
        ok = np.array([(6 <= m <= o - 6) and (m not in EXCL_RATIO) for m in range(o + 1)])
        ratio[:, ~ok] = np.nan
        cal = np.arange(o + 1) % 12
        idx = np.stack([np.nanmean(ratio[:, cal == c], 1) for c in range(12)], 1)
        n = np.stack([np.isfinite(ratio[:, cal == c]).sum(1) for c in range(12)], 1)
        return idx, n

    def seasonal_at(self, Yt_, o):
        NFAM, NREG = self.NFAM, self.NREG
        ri_, nr = self.ratio_index(Yt_, o, self.H_REG)
        ri_ = np.where(np.isfinite(ri_), ri_, 1.0)
        SIR = ri_ / ri_.mean(1, keepdims=True)
        fi, nf = self.ratio_index(Yt_, o, self.H_FR)
        reg_of = np.arange(NFAM * NREG) % NREG
        fi = np.where(np.isfinite(fi), fi, 0.0)
        SIF = (nf * fi + K_SHRINK * SIR[reg_of]) / (nf + K_SHRINK)
        SIF = SIF / SIF.mean(1, keepdims=True)
        return SIR, SIF, nr, nf

    # ------------------------------------------------------------------
    # target-month features
    def event_features(self, ri, ti, cust):
        CATS = self.CATS
        reg = self.reg_id[ri]
        d = {"ramadan_share": self.RAMADAN[ti] * (reg == self.MEA), "lny_share": self.LNY[ti] * (reg == self.APAC),
             "na_retooling": self.NA_RET[ti] * (reg == self.NA), "eu_shutdown": self.EU_SHUT[ti] * (reg == self.EU)}
        for name, (arr, c, r) in self.CUST_EVENTS.items():
            d[name] = arr[ti] * (cust == CATS["Customer_Name"].index(c)) * (reg == CATS["Region"].index(r))
        d["red_sea_export"] = self.RED_SEA[ti] * (self.chan_id[ri] == self.EXPORT) * np.isin(reg, self.RED_SEA_REGIONS)
        d["prebuy"], d["post_prebuy_dip"] = self.PREBUY[ti], self.DIP[ti]
        d["price_change_pct"], d["price_announce_large"] = self.PRICE[ti], self.ANNOUNCE[ti]
        d["months_since_region_entry"] = ti - self.ENTRY[reg]
        return d

    def macro_features(self, ri, ti):
        d = {k: v[ti] for k, v in self.MACRO.items()}
        d["family_lead_macro"] = self.LEAD_VAL[self.fam_id[ri], ti]
        d["family_lead_sign"] = self.LEAD_SIGN[self.fam_id[ri]]
        return d

    def frc_series(self, o, hf):
        frc_id, sku_code, NSKU = self.frc_id, self.sku_code, self.NSKU
        last12, has = hf["Last12_Demand"], hf["has_history"] > 0
        tot = np.bincount(frc_id, weights=np.nan_to_num(last12))
        frc_total = tot[frc_id] / 12
        share = np.where(has & (tot[frc_id] > 0), last12 / tot[frc_id], np.nan)
        cold_w = np.where(~has, frc_total, 0.0)
        sku_sum = np.bincount(sku_code, weights=cold_w, minlength=NSKU)
        split = np.where(~has, nz_div(frc_total, sku_sum[sku_code]), np.nan)
        return frc_total, share, split

    def lifecycle_features(self, o, ri, ti, Y, hf):
        W12 = Y[:, o - 11:o + 1]
        kn = ~np.isnan(W12)
        sku_month = np.where(self.H_SKU @ kn > 0, self.H_SKU @ np.where(kn, W12, 0.0), np.nan)
        sku_level = np.nanmean(sku_month, 1)
        pc = self.pred_code[ri]
        eol = self.eol_mi[ri]
        sl = self.succ_launch_mi[ri]
        frc_total, share, split = self.frc_series(o, hf)
        return {"months_since_launch": ti - self.launch_ref[ri], "months_to_eol": eol - ti,
                "after_eol": (ti > np.nan_to_num(eol, nan=1e9)).astype(float), "is_successor": (pc >= 0).astype(float),
                "is_predecessor": self.is_pred[ri].astype(float),
                "pred_sku_level": np.where(pc >= 0, sku_level[np.maximum(pc, 0)], np.nan),
                "months_since_successor_launch": ti - sl,
                "pred_taper": ((ti >= np.nan_to_num(sl, nan=1e9)) & (ti <= np.nan_to_num(eol, nan=1e9))).astype(float),
                "frc_total_12": frc_total[ri], "frc_share": share[ri], "cold_split_share": split[ri]}

    # ------------------------------------------------------------------
    # assemble
    def build_rows(self, o, ri, ti, Yh_, Yt_, targets=True):
        CATS, STATIC = self.CATS, self.STATIC
        hf = self.hist_features(Yh_, o)
        SIR, SIF, _, _ = self.SI[o] if Yt_ is self.Yt and o in self.SI else self.seasonal_at(Yt_, o)
        h = ti - o
        cal = ti % 12
        cust = self.cust_mat[ri, o]
        d = {"Origin": MONTHS[np.full(len(ri), o)], "Date": MONTHS[ti],
             "SKU_ID": pd.Categorical.from_codes(self.sku_code[ri], CATS["SKU_ID"]),
             "Region": pd.Categorical.from_codes(self.reg_id[ri], CATS["Region"]), "h": h.astype(np.int8)}
        if targets:
            y = Yt_[ri, ti]
            pc = self.PCm[ri, ti]
            d.update({"y": y, "y_pc_uplift": np.where(pc, y * PC_UPLIFT, y), "w_train": self.Wm[ri, ti],
                      "w_train_pc": self.Wpcm[ri, ti], "Is_PC_target": pc.astype(np.int8)})
        for c in ["Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application", "Sales_Channel"]:
            d[c] = pd.Categorical.from_codes(STATIC[c][ri], CATS[c])
        d["Customer_Name"] = pd.Categorical.from_codes(cust, CATS["Customer_Name"])
        for k in HIST_NUM:
            d[k] = hf[k][ri]
        d["SB_Class_24"] = pd.Categorical.from_codes(hf["SB_Class_24"][ri], CATS["SB_Class_24"])
        d["months_since_customer_switch"] = ti - np.where(np.nan_to_num(self.switch_mi, nan=1e9) <= o, self.switch_mi, np.nan)[ri]
        d["si_region_t"] = SIR[self.reg_id[ri], cal]
        d["si_famreg_t"] = SIF[self.fr_id[ri], cal]
        d["level_si_12"] = hf["roll_mean_12"][ri] * d["si_famreg_t"]
        last3 = SIF[:, [(o - 2) % 12, (o - 1) % 12, o % 12]].mean(1)
        d["level_si_3"] = hf["roll_mean_3"][ri] / last3[self.fr_id[ri]] * d["si_famreg_t"]
        m1 = ti - 12 * np.ceil(h / 12).astype(int)
        a, b = hf["Ylev"][ri, m1], hf["Ylev"][ri, m1 - 12]
        d["y_same_month"] = a
        d["y_same_month_mean2"] = np.nanmean(np.c_[a, b], 1)
        d["month"], d["quarter"], d["year"] = cal + 1, cal // 3 + 1, 2019 + ti // 12
        gap = ti - hf["last_order_mi"][ri]
        cyc = hf["Order_Cycle_24"][ri]
        d["months_from_last_order_t"] = gap
        d["phase_on"] = np.where(np.isfinite(gap) & np.isfinite(cyc), np.mod(gap, np.where(np.isfinite(cyc), cyc, 1)) == 0, False)
        d.update(self.event_features(ri, ti, cust))
        d.update(self.macro_features(ri, ti))
        d.update(self.lifecycle_features(o, ri, ti, Yh_, hf))
        d.update({k: v[ri] for k, v in self.group_features(Yh_, o, hf).items()})
        df = pd.DataFrame(d)
        for c in df.columns:
            if c in INT8:
                df[c] = df[c].astype(np.int8)
            elif c in ("y", "y_pc_uplift") or (df[c].dtype.kind == "f" and c not in ("Origin", "Date")):
                df[c] = df[c].astype(np.float32)
            elif df[c].dtype.kind == "i" and c not in ("h", "w_train", "w_train_pc", "Is_PC_target"):
                df[c] = df[c].astype(np.float32)
        return df

    def grid_rows(self, o):
        ri, ti = [], []
        for h in range(1, min(H, LAST_MI - o) + 1):
            s = np.nonzero(self.G[:, o + h])[0]
            ri.append(s); ti.append(np.full(len(s), o + h))
        return np.concatenate(ri), np.concatenate(ti)

    def test_keys(self):
        """test.csv rows with their series index, in test.csv order."""
        tk = self.test[SERIES + ["Date", "mi"]].merge(self.univ[SERIES + ["sidx"]], on=SERIES, how="left", validate="many_to_one")
        return tk

    def build_train(self, origins=None):
        return pd.concat([self.build_rows(o, *self.grid_rows(o), self.Yh, self.Yt) for o in (origins or ORIGINS)],
                         ignore_index=True)

    def build_test(self, tk):
        return self.build_rows(TEST_ORIGIN, tk["sidx"].to_numpy(), tk["mi"].to_numpy(), self.Yh, self.Yt, targets=False)


# ---------------------------------------------------------------------------
def cold_start_base(fb, launch_curves, hf93, checks):
    """Cold-start bases of the 3 planned launches at the 2026-10 origin (notebook cell cold_start)."""
    cm, sku, test = fb.cm, fb.sku, fb.test
    pairs = sku[sku["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]].rename(columns={"SKU_ID": "succ", "Replaces_SKU": "pred"})
    pairs = pairs.merge(sku[["SKU_ID", "EOL_Date", "Product_Family"]].rename(columns={"SKU_ID": "pred", "EOL_Date": "pred_EOL"}), on="pred")
    hist_skus = set(cm["SKU_ID"])
    hist_pairs = pairs[pairs["succ"].isin(hist_skus)].sort_values("succ")
    plan = pairs[~pairs["succ"].isin(hist_skus)].sort_values("succ")
    sm_sku = cm[cm["y"].notna()].groupby(["SKU_ID", "Date"])["y"].sum()
    fam_tot = cm.groupby(["Product_Family", "Date"])["y"].sum()
    pn = launch_curves.assign(r=launch_curves["predecessor_units"] / launch_curves["predecessor_level"])
    rows = []
    for p in plan.itertuples():
        L = p.Launch_Date
        rel0 = LAST_MI - ts_mi(L)
        a, b = rel0 - 11, rel0
        ratio = pn[pn["months_since_launch"].between(a, b)].groupby("pair")["r"].mean().mean()
        q = sm_sku.loc[p.pred]
        plain = q[q.index >= "2025-11-01"].mean()
        rel = []
        for h_ in hist_pairs.itertuples():
            Lh = h_.Launch_Date
            f = fam_tot.loc[h_.Product_Family]
            base = f[(f.index >= Lh - pd.DateOffset(months=12)) & (f.index < Lh)].mean()
            w = f[(f.index >= Lh + pd.DateOffset(months=a)) & (f.index <= Lh + pd.DateOffset(months=b))].mean()
            g = pn[(pn["pair"] == f"{h_.pred}->{h_.succ}") & pn["months_since_launch"].between(a, b)]
            rel.append(g["r"].mean() / (w / base))
        ts_ = test[test["SKU_ID"] == p.succ]
        rows.append({"successor": p.succ, "predecessor": p.pred, "launch": L.strftime("%Y-%m"), "pred_EOL": p.pred_EOL.strftime("%Y-%m"),
                     "origin_window_vs_launch": f"{a} to {b}", "base_plain": plain, "hist_pred_ratio": ratio, "base_taper": plain / ratio,
                     "family_rel_ratio": np.mean(rel), "base_family_norm": plain / np.mean(rel),
                     "test_series": ts_[SERIES].drop_duplicates().shape[0], "test_rows": len(ts_)})
    cold_base = pd.DataFrame(rows)
    exp_plain, exp_taper = [315.1, 314.6, 364.0], [271.7, 284.7, 288.2]
    checks.check("cold_start: successors are PMP-020, PTC-029, THM-012",
                 list(cold_base["successor"]) == ["PMP-020", "PTC-029", "THM-012"], list(cold_base["successor"]),
                 ["PMP-020", "PTC-029", "THM-012"])
    checks.check("cold_start: base_plain matches 03_eda", bool(np.allclose(cold_base["base_plain"], exp_plain, atol=0.1)),
                 [round(v, 2) for v in cold_base["base_plain"]], exp_plain, "tolerance 0.1")
    checks.check("cold_start: base_taper matches 03_eda", bool(np.allclose(cold_base["base_taper"], exp_taper, atol=0.1)),
                 [round(v, 2) for v in cold_base["base_taper"]], exp_taper, "tolerance 0.1")
    thm = cold_base.loc[cold_base["successor"] == "THM-012", "base_family_norm"].iloc[0]
    checks.check("cold_start: THM-012 base_family_norm is 300.6", abs(thm - 300.6) < 0.1, round(float(thm), 2), 300.6,
                 "tolerance 0.1")
    ramp = launch_curves[launch_curves["months_since_launch"].between(0, 23)].pivot(
        index="months_since_launch", columns="pair", values="normalised")
    ramp_mean = ramp.mean(axis=1)
    for k, (a, b) in {"ramp_m1_3": (0, 3), "ramp_m4_6": (3, 6), "ramp_m7_12": (6, 12), "ramp_m13_24": (12, 24)}.items():
        cold_base[k] = ramp_mean.iloc[a:b].mean()
    fs = fb.frc_series(TEST_ORIGIN, hf93)
    ci = fb.univ.index[~fb.univ["Has_History"]].to_numpy()
    split = pd.Series(fs[2][ci]).groupby(fb.univ.loc[ci, "SKU_ID"].to_numpy()).sum()
    checks.check("cold_start: split shares sum to 1 per SKU", bool(np.allclose(split, 1.0)),
                 {k: round(float(v), 6) for k, v in split.items()}, 1.0)
    return cold_base


def assemble_checks(train, test_feat, test_raw, checks):
    """The asserts of the notebook's assemble cell."""
    date_ok = (test_feat["Date"].dt.strftime("%Y-%m").to_numpy() == test_raw["Date"].to_numpy()).all()
    checks.check("assemble: test Date equals test.csv row by row", bool(date_ok), None, None)
    sku_ok = (test_feat["SKU_ID"].astype(str).to_numpy() == test_raw["SKU_ID"].to_numpy()).all()
    checks.check("assemble: test SKU_ID equals test.csv row by row", bool(sku_ok), None, None)
    reg_ok = (test_feat["Region"].astype(str).to_numpy() == test_raw["Region"].to_numpy()).all()
    checks.check("assemble: test Region equals test.csv row by row", bool(reg_ok), None, None)
    n_series = test_feat[SERIES].drop_duplicates().shape[0]
    checks.check("assemble: test h in 1..19 and 3,068 series", bool(test_feat["h"].between(1, 19).all()) and n_series == 3068,
                 n_series, 3068)
    n_dup = int(train.duplicated(["Origin", "Date", "SKU_ID", "Region"]).sum())
    checks.check("assemble: train keys unique", n_dup == 0, n_dup, 0)


def leakage_check(fb, o_t, checks=None, seed=42):
    """Rebuild the rows of origin o_t with every value after the origin replaced by noise.

    Returns the list of columns that changed; only the targets y and y_pc_uplift may change.
    """
    rng = np.random.default_rng(seed)
    Yt_n, Yh_n = fb.Yt.copy(), fb.Yh.copy()
    Yt_n[:, o_t + 1:] = rng.uniform(0, 5000, size=Yt_n[:, o_t + 1:].shape)
    Yh_n[:, o_t + 1:] = rng.uniform(0, 5000, size=Yh_n[:, o_t + 1:].shape)
    ri_t, ti_t = fb.grid_rows(o_t)
    orig = fb.build_rows(o_t, ri_t, ti_t, fb.Yh, fb.Yt)
    noisy = fb.build_rows(o_t, ri_t, ti_t, Yh_n, Yt_n)
    changed = [c for c in orig.columns if not orig[c].equals(noisy[c])]
    if checks is not None:
        leaked = sorted(set(changed) - {"y", "y_pc_uplift"})
        checks.check("test_leakage: only y and y_pc_uplift change when the future is noise", not leaked, leaked, [],
                     f"origin {MONTHS[o_t]:%Y-%m}, {len(orig)} rows, {len(orig.columns)} columns")
        checks.check("test_leakage: the noise reached the targets", "y" in changed, changed, ["y", "y_pc_uplift"])
    return changed


def self_checks(fb, train, test_feat, hf93, checks):
    """The notebook's test_leakage, test_recompute, test_profile and test_tables cells as recorded checks."""
    cm, univ, sp = fb.cm, fb.univ, fb.sp
    # (a) leakage
    leakage_check(fb, BACKTEST[0], checks)

    # (b) recompute three features with pandas
    rs = np.random.default_rng(7)
    bad, n_checked = 0, 0
    for o in [ts_mi(pd.Timestamp("2022-03-01")), HOLDOUT, ORIGINS[-1]]:
        od = MONTHS[o]
        tab = train[(train["Origin"] == od) & (train["h"] == 1)].set_index(SERIES)
        pick = tab.index[rs.choice(len(tab), 50, replace=False)]
        for sku_, reg_ in pick:
            s = cm[(cm["SKU_ID"] == sku_) & (cm["Region"] == reg_) & (cm["Date"] <= od)]
            msw = fb.switch_mi[univ.index[(univ["SKU_ID"] == sku_) & (univ["Region"] == reg_)][0]]
            lev = s[s["mi"] >= msw] if np.isfinite(msw) and msw <= o else s
            rm12 = lev.loc[lev["Date"] > od - pd.DateOffset(months=12), "y_hist"].mean()
            l0 = lev.loc[lev["Date"] == od, "y_hist"]
            l0 = l0.iloc[0] if len(l0) else np.nan
            pos = s.loc[s["y_hist"] > 0, "mi"]
            msl = o - pos.max() if len(pos) else np.nan
            row = tab.loc[(sku_, reg_)]
            for name, exp in [("roll_mean_12", rm12), ("lag_0", l0), ("months_since_last_order", msl)]:
                got = row[name]
                n_checked += 1
                if not ((np.isnan(exp) and np.isnan(got)) or abs(exp - got) <= 1e-3 * max(1, abs(exp))):
                    bad += 1
    checks.check("test_recompute: pandas recomputation matches the training table", bad == 0, bad, 0,
                 f"{n_checked} values checked")

    # (c) profile
    p93 = univ[SERIES].assign(Last12_04=hf93["Last12_Demand"], MSL_04=hf93["months_since_last_order"])[fb.hist] \
        .merge(sp[SERIES + ["Last12_Demand", "Months_Since_Last_Order"]], on=SERIES)
    d_l12 = ~np.isclose(p93["Last12_04"], p93["Last12_Demand"])
    checks.check("test_profile: Last12_Demand matches series_profile", not d_l12.any(), int(d_l12.sum()), 0,
                 f"{len(p93)} history series")

    # (d) and (e) tables
    mdiff = lambda df: (df["Date"].dt.year - df["Origin"].dt.year) * 12 + df["Date"].dt.month - df["Origin"].dt.month
    checks.check("test_tables: train Origin < Date <= 2026-10",
                 bool((train["Date"] > train["Origin"]).all() and (train["Date"] <= LAST_MONTH).all()), None, None)
    checks.check("test_tables: h equals the month difference",
                 bool((mdiff(train) == train["h"]).all() and (mdiff(test_feat) == test_feat["h"]).all()), None, None)
    checks.check("test_tables: test Date 2026-11 to 2028-05",
                 test_feat["Date"].min() == pd.Timestamp("2026-11-01") and test_feat["Date"].max() == END,
                 f"{test_feat['Date'].min():%Y-%m} to {test_feat['Date'].max():%Y-%m}", "2026-11 to 2028-05")
    grouped = [c for g in GROUPS.values() for c in g]
    diff = sorted(set(train.columns) ^ set(grouped))
    checks.check("test_tables: every train column in exactly one group", sorted(grouped) == sorted(train.columns), diff, [])
    extra = sorted(set(test_feat.columns) ^ (set(train.columns) - set(GROUPS["target"])))
    checks.check("test_tables: test columns are train columns without targets", not extra, extra, [])
    all_nan = [c for c in FEATURES if train[c].isna().all()]
    checks.check("test_tables: no feature entirely NaN in train", not all_nan, all_nan, [])


# ---------------------------------------------------------------------------
DESC = {
    "Origin": "forecast origin month (features use data up to and including it)", "Date": "target month",
    "SKU_ID": "SKU", "Region": "region", "h": "months ahead, Date minus Origin (1..19)",
    "y": "target: Units_Demand with Likely_Zero_Order = 0, NaN if unknown", "y_pc_uplift": "target, Possible_Constraint cells x1.28",
    "w_train": "1 if y known and not COVID, one-off or Possible_Constraint (mask treatment)",
    "w_train_pc": "1 if y known and not COVID or one-off (uplift treatment)", "Is_PC_target": "target cell is Possible_Constraint",
    "Product_Family": "product family", "Business_Unit": "business unit", "Size_Class": "size class",
    "Powertrain_Application": "EV, ICE or Universal", "Sales_Channel": "sales channel", "Customer_Name": "customer at the origin",
    "lag_0": "y_hist at the origin month", "lag_1": "y_hist 1 month before the origin", "lag_2": "y_hist 2 months before the origin",
    "lag_5": "y_hist 5 months before the origin", "lag_11": "y_hist 11 months before the origin",
    "roll_mean_3": "mean of y_hist over the last 3 months", "roll_mean_6": "mean over the last 6 months",
    "roll_mean_12": "mean over the last 12 months", "roll_mean_24": "mean over the last 24 months",
    "roll_median_6": "median over the last 6 months", "roll_median_12": "median over the last 12 months",
    "roll_std_12": "std over the last 12 months", "roll_max_12": "max over the last 12 months",
    "n_known_12": "known y_hist cells in the last 12 months (post-switch months only for switched series)", "nz_mean_12": "mean of non-zero months in the last 12 (order size)",
    "ewma_03": "exponential level, alpha 0.3, known months to the origin", "momentum_3_12": "roll_mean_3 / roll_mean_12",
    "yoy_12": "roll_mean_12 / mean of the 12 months before", "Total_Demand": "sum of y_hist to the origin",
    "Last12_Demand": "sum of y_hist over the last 12 months", "series_age": "months since the first known month",
    "has_history": "any known y_hist to the origin", "months_since_customer_switch": "target month minus the customer switch month (switch at or before the origin)",
    "zero_share_24": "share of zero months in the last 24, from the first order month", "ADI_24": "average demand interval, last 24 months",
    "CV2_24": "squared CV of non-zero sizes, last 24 months", "SB_Class_24": "Syntetos-Boylan class, last 24 months (too_few_orders: under 2 order months; no_history: no known month)",
    "Order_Cycle_24": "modal gap between order months, last 24 months (1..12)", "months_since_last_order": "origin minus the last positive month",
    "dormant": "months_since_last_order >= 6", "months_from_last_order_t": "target month minus the last positive month",
    "phase_on": "months_from_last_order_t is a multiple of Order_Cycle_24",
    "si_region_t": "region seasonal index of the target month, at the origin", "si_famreg_t": "family x region index (shrunk), target month",
    "level_si_12": "roll_mean_12 x si_famreg_t", "level_si_3": "deseasonalised roll_mean_3 x si_famreg_t",
    "y_same_month": "y_hist in the latest month with the target's calendar month, at or before the origin",
    "y_same_month_mean2": "mean of y_same_month and the same month one year earlier",
    "month": "target calendar month", "quarter": "target quarter", "year": "target year",
    "ramadan_share": "share of the target month in Ramadan (MEA rows only)", "lny_share": "share in Lunar New Year (Asia Pacific rows only)",
    "na_retooling": "North America July retooling (NA rows)", "eu_shutdown": "Europe August shutdown (Europe rows)",
    "orion_na_shutdown": "EV-062 Orion Driveline NA shutdown 2027-07/08", "helios_india_line2": "EV-052 Helios Auto Parts India second line, from 2025-09",
    "nexon_strike": "EV-038 Nexon Motor Group Europe strike 2023-10/11", "red_sea_export": "EV-039 Red Sea disruption, Export to Europe or MEA, 2024-01..03",
    "prebuy": "pre-buy months 2022-11 and 2022-12", "post_prebuy_dip": "dip month 2023-01", "price_change_pct": "January list-price increase in %",
    "price_announce_large": "large price increase announced (EV-030, 2022-11)", "months_since_region_entry": "months since the region opened (MEA 2022-01)",
    "pmi_d12_lag2": "ISM PMI 12-month change at t-2", "pmi_d12_lag3": "ISM PMI 12-month change at t-3",
    "nvo_d12_lag2": "new vehicle orders 12-month change at t-2", "nvo_d12_lag3": "new vehicle orders 12-month change at t-3",
    "autoprod_yoy_lag2": "auto production YoY % at t-2", "autoprod_yoy_lag3": "auto production YoY % at t-3",
    "util_d12_lag0": "industrial utilisation 12-month change at t", "util_d12_lag1": "at t-1", "util_d12_lag2": "at t-2",
    "ev_index": "EV adoption index at t", "ev_index_d12": "EV adoption index 12-month change at t",
    "family_lead_macro": "family lead indicator (macro_best_lag.csv) 12-month change at its lag", "family_lead_sign": "sign of that correlation",
    "months_since_launch": "target minus Launch_Date (First_Date if launched before 2019)", "months_to_eol": "EOL month minus target",
    "after_eol": "target after the EOL month", "is_successor": "SKU replaces another SKU", "is_predecessor": "SKU is replaced by a successor",
    "pred_sku_level": "predecessor SKU mean monthly total over the 12 months to the origin",
    "months_since_successor_launch": "target minus the successor's launch (predecessors)",
    "pred_taper": "target between the successor launch and own EOL", "frc_total_12": "family-region-channel mean monthly y_hist, last 12 months",
    "frc_share": "series share of its family-region-channel group, last 12 months",
    "cold_split_share": "split of the SKU total over its series without history (by frc_total_12)",
    "fr_level_12": "family x region mean monthly y_hist total (coverage-scaled), last 12 months",
    "fr_trend_12_24": "family x region scaled total: 12-month mean / 24-month mean",
    "fam_trend_12_24": "family scaled total: 12-month mean / 24-month mean",
    "reg_trend_12_24": "region scaled total: 12-month mean / 24-month mean",
    "fr_share_12": "Last12_Demand / family x region y_hist sum, last 12 months",
    "fr_share_change": "fr_share_12 / the same share in months 13 to 24 before the origin",
}
FROM = {"key": "key", "target": "target (not a feature)", "static": "static", "history": "origin history",
        "intermittency": "origin history", "seasonal": "origin history + target month", "calendar": "target month",
        "event": "target month", "macro": "target month", "lifecycle": "static + target month + origin history",
        "group_trend": "origin history"}


def feature_dictionary(train):
    dict_rows = []
    for g, cols in GROUPS.items():
        for c in cols:
            safe = "not a feature" if g in ("key", "target") else "yes"
            if g == "macro":
                safe = "yes; values in the test window are projections" + ("; lag chosen on full history" if c.startswith("family_lead") else "")
            if c == "year":
                safe = "yes; but test years 2027 and 2028 never occur in training (extrapolation), see the section 10 decision"
            dict_rows.append({"column": c, "group": g, "dtype": str(train[c].dtype), "description": DESC[c],
                              "computed_from": FROM[g], "leakage_safe": safe})
    return pd.DataFrame(dict_rows)


def origin_summary(train, test_feat):
    train_sid = train["SKU_ID"].cat.codes.astype(np.int32) * 10 + train["Region"].cat.codes
    osum = train.assign(sid=train_sid).groupby("Origin").agg(rows=("h", "size"), series=("sid", "nunique"),
                                       horizons=("h", "max"), share_masked=("w_train", lambda s: 1 - s.mean()),
                                       share_unknown_y=("y", lambda s: s.isna().mean())).reset_index()
    osum = pd.concat([osum, pd.DataFrame([{"Origin": LAST_MONTH, "rows": len(test_feat), "series": 3068, "horizons": 19,
                                            "share_masked": np.nan, "share_unknown_y": np.nan}])], ignore_index=True)
    osum["role"] = ["test" if o == LAST_MONTH else "backtest" if o in MONTHS[BACKTEST] else "holdout" if o == MONTHS[HOLDOUT] else "train"
                    for o in osum["Origin"]]
    return osum


def pc_uplift_table(fb, train, test_feat, tk):
    """History columns recomputed on y_hist_pc for the Electrical Assemblies rows (all origins and the test origin)."""
    pc_parts = []
    for o in ORIGINS:
        ri, ti = fb.grid_rows(o)
        keep = fb.ela[ri]
        part = fb.build_rows(o, ri[keep], ti[keep], fb.Yh_pc, fb.Yt)[GROUPS["key"] + PC_COLS]
        base = train.loc[(train["Origin"] == MONTHS[o]) & (train["Product_Family"] == "Electrical Assemblies"), ["SKU_ID", "Region", "h"]]
        if not np.array_equal(part[["SKU_ID", "Region", "h"]].astype(str).to_numpy(), base.astype(str).to_numpy()):
            raise ValueError(f"uplift rows do not line up with features_train at origin {MONTHS[o]:%Y-%m}")
        pc_parts.append(part)
    keep_t = fb.ela[tk["sidx"].to_numpy()]
    part = fb.build_rows(TEST_ORIGIN, tk["sidx"].to_numpy()[keep_t], tk["mi"].to_numpy()[keep_t], fb.Yh_pc, fb.Yt,
                         targets=False)[GROUPS["key"] + PC_COLS]
    pc_parts.append(part)
    pc_tab = pd.concat(pc_parts, ignore_index=True)
    n_ela = int((train["Product_Family"] == "Electrical Assemblies").sum()), int(keep_t.sum())
    return pc_tab, n_ela


def load_inputs(paths):
    inputs = {
        "cm": pd.read_parquet(paths.upstream("data/processed/clean_monthly.parquet")),
        "sp": pd.read_parquet(paths.upstream("data/processed/series_profile.parquet")),
        "sku": pd.read_parquet(paths.upstream("data/processed/sku_master_clean.parquet")),
        "macro": pd.read_parquet(paths.upstream("data/processed/macro_clean.parquet")),
        "ev": pd.read_parquet(paths.upstream("data/processed/events_clean.parquet")),
        "ev_month": pd.read_parquet(paths.upstream("data/processed/events_monthly.parquet")),
        "best_lag": pd.read_csv(paths.upstream("reports/eda/macro_best_lag.csv")),
        "launch_curves": pd.read_csv(paths.upstream("reports/eda/launch_curves.csv")),
    }
    test = pd.read_csv(paths.raw("test.csv"))
    test["Date"] = pd.to_datetime(test["Date"], format="%Y-%m")
    inputs["test"] = test
    return inputs


def run(paths, checks=None):
    """Run the feature stage and write its tables. Returns row counts per output file."""
    checks = checks if checks is not None else Checks("features")
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
        return _run(paths, checks)


def _run(paths, checks):
    inp = load_inputs(paths)
    launch_curves = inp.pop("launch_curves")
    fb = FeatureBuilder(checks=checks, **inp)
    del inp

    hf93 = fb.hist_features(fb.Yh, TEST_ORIGIN)
    gf93 = fb.group_features(fb.Yh, TEST_ORIGIN, hf93)
    checks.check("group_trend: group feature columns", list(gf93) == GT_COLS, list(gf93), GT_COLS)
    ok_s = np.isfinite(gf93["fr_share_12"])
    sums = np.bincount(fb.fr_id[ok_s], weights=gf93["fr_share_12"][ok_s])[np.unique(fb.fr_id[ok_s])]
    checks.check("group_trend: fr_share_12 sums to 1 in every family x region at 2026-10", bool(np.allclose(sums, 1.0)),
                 [float(sums.min()), float(sums.max())], 1.0)

    cold_base = cold_start_base(fb, launch_curves, hf93, checks)
    io.write_csv(cold_base, paths.data_processed / "cold_start_base.csv")

    t0 = time.time()
    train = fb.build_train()
    tk = fb.test_keys()
    checks.check("assemble: every test row has a series", bool(tk["sidx"].notna().all() and len(tk) == len(fb.test)),
                 int(tk["sidx"].isna().sum()), 0)
    test_feat = fb.build_test(tk)
    test_raw = pd.read_csv(paths.raw("test.csv"))
    assemble_checks(train, test_feat, test_raw, checks)
    del test_raw

    self_checks(fb, train, test_feat, hf93, checks)

    pc_tab, n_ela = pc_uplift_table(fb, train, test_feat, tk)
    checks.check("export: uplift table rows equal Electrical Assemblies rows", len(pc_tab) == sum(n_ela), len(pc_tab), sum(n_ela))
    fdict = feature_dictionary(train)
    osum = origin_summary(train, test_feat)

    counts = {"features_train.parquet": len(train), "features_test.parquet": len(test_feat),
              "features_pc_uplift.parquet": len(pc_tab), "cold_start_base.csv": len(cold_base),
              "feature_dictionary.csv": len(fdict), "origin_summary.csv": len(osum)}
    shapes = {"features_train.parquet": list(train.shape), "features_test.parquet": list(test_feat.shape)}
    io.write_parquet(pc_tab, paths.data_processed / "features_pc_uplift.parquet")
    del pc_tab, fb
    io.write_csv(fdict, paths.reports_features / "feature_dictionary.csv")
    io.write_csv(osum, paths.reports_features / "origin_summary.csv")
    io.write_parquet(test_feat, paths.data_processed / "features_test.parquet")
    del test_feat
    gc.collect()
    io.write_parquet(train, paths.data_processed / "features_train.parquet")
    del train
    gc.collect()
    checks.check("export: features_train shape", shapes["features_train.parquet"][1] == 100, shapes["features_train.parquet"],
                 "100 columns", f"built in {time.time() - t0:.1f}s")
    checks.check("export: features_test shape", shapes["features_test.parquet"][1] == 95, shapes["features_test.parquet"],
                 "95 columns")
    return counts
