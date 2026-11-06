#!/usr/bin/env python
"""
r21_emd_remapping.py - whole-map Wasserstein (EMD) remapping for waveform/ISI-matched cells across days (R21).

Uses the lab's own NSK function (_prototypes/cell_remapping/src/wasserstein_distance.pot_sliced_wasserstein)
on the valid (occupied) rate-map bins as weighted points, weights = normalized rate -- same call as
remapping.py 'whole' score. Rate maps come from Cross_Session/unit_cache (10x10, 4 cm bins, speed-filtered
3-100 cm/s). Run in env 'consorted' (no installs needed).

Per matched pair (unit_i in s1 <-> unit_j in s2):
  emd_match   : EMD(map_i, map_j)
  emd_null    : mean EMD(map_i, other units on the SAME tetrode in s2)  (non-matched, same-tetrode)
  emd_half    : EMD between split-half maps of unit_i within s1 (noise floor)
  ratio       : emd_match / emd_null    (<1 = more stable than non-matched cells)
Stats: animal-level means, AS vs WT (N=11 v 11).  Spatial label: grid/border >= WT-only 95th pct thresholds
(from combined_spatial_coverage_ppmfixed_rigbox.csv) in either session, and Skaggs SI tertiles as alternative.
"""
import os, sys, json, re, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage, stats

NSK = Path("C:/Users/EphysLaptop/Documents/code/python/NSK-isolated")
os.chdir(NSK); sys.path.insert(0, str(NSK))
from _prototypes.cell_remapping.src.wasserstein_distance import pot_sliced_wasserstein  # noqa: E402

R21 = Path("C:/Users/EphysLaptop/Documents/R21_local")
CS = R21 / "Cross_Session"
MATCHED = CS / "crossday_cells_matched.csv"
CLASS_CSV = R21 / "AS_vs_WT_Analysis" / "data_ppmfixed" / "combined_spatial_coverage_ppmfixed_rigbox.csv"
OUT = CS / ("crossday_emd_64.csv" if int(os.environ.get("R21_EMD_RES", "64")) == 64 else "crossday_emd.csv")
GRID_T, BORDER_T = 0.548, 0.628   # WT-only population 95th pct (PPM-fixed)
RES = int(os.environ.get("R21_EMD_RES", "64"))           # 64 = NSK default (unit_cache64); 10 = legacy 4 cm bins (unit_cache)
NB = RES
BIN_CM = 40.0 / NB
CACHE_DIR = "unit_cache64" if RES == 64 else "unit_cache"
CENT = (np.arange(NB) + 0.5) * BIN_CM
YY, XX = np.meshgrid(CENT, CENT, indexing="ij")
COORDS = np.column_stack([YY.ravel(), XX.ravel()])
SMOOTHING_FACTOR = 3                                      # same as r21 spatial scores / NSK rate_map
KERNLEN = int(SMOOTHING_FACTOR * 8); STD = int(0.2 * KERNLEN)
OCC_THR = 1e-4                                            # NSK: ratemap=0 where normalized smoothed occupancy < 1e-4
N_PROJ, SEED = 200, 0
if RES == 64:
    import cv2
    from library.maps.map_utils import _gkern
    GK = _gkern(KERNLEN, STD)

_cache = {}


def load_sess(s):
    if s not in _cache:
        z = np.load(CS / CACHE_DIR / f"{s}.npz", allow_pickle=True)
        _cache[s] = {k: z[k] for k in ("occ_full", "occ_h0", "occ_h1", "cnt_full", "cnt_h0", "cnt_h1", "ids")}
        if len(_cache) > 40:
            _cache.pop(next(iter(_cache)))
    return _cache[s]


def rate_map(cnt, occ):
    """NSK-style (library/maps/rate_map.py) for RES=64: spike & occupancy maps smoothed with the same Gaussian kernel
    (cv2.filter2D, kernlen=24, std=4 bins), each normalised by its max, rate = spk/occ where occ >= 1e-4 else 0.
    RES=10 keeps the earlier light scipy smoothing for comparison."""
    if RES == 64:
        o = cv2.filter2D((occ / max(occ.sum(), 1e-9)).astype(np.float64), -1, GK); o = o / max(o.max(), 1e-12)
        c = cv2.filter2D(cnt.astype(np.float64), -1, GK); c = c / max(c.max(), 1e-12)
        valid = o >= OCC_THR
        r = np.where(valid, c / np.where(o > 0, o, 1), 0.0)
        return r, valid
    c = ndimage.gaussian_filter(cnt, 1.0, mode="constant"); o = ndimage.gaussian_filter(occ, 1.0, mode="constant")
    valid = (occ > 0) & (o > 0.1)
    return np.where(valid, c / np.where(o > 0, o, 1), 0.0), valid


def emd(rm_a, va, rm_b, vb):
    va = va & (rm_a > 0); vb = vb & (rm_b > 0)   # zero-weight bins add nothing to the transport cost
    wa, wb = rm_a[va], rm_b[vb]
    if wa.sum() <= 0 or wb.sum() <= 0 or va.sum() < 5 or vb.sum() < 5:
        return np.nan
    return float(pot_sliced_wasserstein(COORDS[va.ravel()], COORDS[vb.ravel()], wa / wa.sum(), wb / wb.sum(),
                                        n_projections=N_PROJ, seed=SEED))


def skaggs(rm, occ, valid):
    p = occ[valid] / occ[valid].sum(); r = rm[valid]; m = (p * r).sum()
    if m <= 0:
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * r * np.log2(np.maximum(r, 1e-12) / m)
    return float(np.nansum(t) / m)


def tet_of(uid):
    m = re.search(r"_T(\d+)U\d+$", uid)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    M = pd.read_csv(MATCHED)
    if a.limit:
        M = M.sample(a.limit, random_state=0)
    C = pd.read_csv(CLASS_CSV).drop_duplicates("unit_id").set_index("unit_id")
    rows = []
    for n, r in enumerate(M.itertuples(index=False)):
        try:
            A, B = load_sess(r.s1), load_sess(r.s2)
            ia = list(A["ids"]).index(r.unit_i); ib = list(B["ids"]).index(r.unit_j)
        except Exception as e:
            print("skip", r.unit_i, r.unit_j, repr(e)[:80]); continue
        ra, va = rate_map(A["cnt_full"][ia], A["occ_full"])
        rb, vb = rate_map(B["cnt_full"][ib], B["occ_full"])
        e_match = emd(ra, va, rb, vb)
        tj = tet_of(r.unit_j)
        nulls = []
        for k, uid in enumerate(B["ids"]):
            if k != ib and tet_of(str(uid)) == tj:
                rk, vk = rate_map(B["cnt_full"][k], B["occ_full"])
                nulls.append(emd(ra, va, rk, vk))
        nulls = [x for x in nulls if np.isfinite(x)]
        h0, v0 = rate_map(A["cnt_h0"][ia], A["occ_h0"]); h1, v1 = rate_map(A["cnt_h1"][ia], A["occ_h1"])
        e_half = emd(h0, v0, h1, v1)
        g = [C.grid_score.get(u, np.nan) for u in (r.unit_i, r.unit_j)]
        b = [C.border_score.get(u, np.nan) for u in (r.unit_i, r.unit_j)]
        rows.append(dict(animal=r.animal, genotype=r.genotype, s1=r.s1, s2=r.s2, gap_days=r.gap_days,
                         unit_i=r.unit_i, unit_j=r.unit_j, cls=r.cls_i,
                         emd_match=e_match, emd_null=float(np.mean(nulls)) if nulls else np.nan, n_null=len(nulls),
                         emd_half=e_half, si=skaggs(ra, A["occ_full"], va),
                         gridborder=bool(np.nanmax(g + [-9]) >= GRID_T or np.nanmax(b + [-9]) >= BORDER_T)))
        if (n + 1) % 100 == 0:
            print(f"{n+1}/{len(M)}", flush=True)
    D = pd.DataFrame(rows)
    D["ratio"] = D.emd_match / D.emd_null
    D["excess"] = D.emd_match - D.emd_null
    D.to_csv(OUT if not a.limit else CS / "crossday_emd_TEST.csv", index=False)
    print(f"\n{len(D)} pairs | finite match {D.emd_match.notna().sum()} | with null {D.emd_null.notna().sum()}")
    print(f"pooled medians: matched {D.emd_match.median():.3f}  non-matched-sametet {D.emd_null.median():.3f}  within-session halves {D.emd_half.median():.3f}")
    ok = D.dropna(subset=["emd_match", "emd_null"])
    print(f"matched < null in {(ok.emd_match < ok.emd_null).mean()*100:.1f}% of pairs; Wilcoxon p={stats.wilcoxon(ok.emd_match, ok.emd_null).pvalue:.2e}")
    # animal-level AS vs WT
    def cmpg(sub, col, lab):
        am = sub.dropna(subset=[col]).groupby(["animal", "genotype"])[col].mean().reset_index()
        x, y = am[am.genotype == "AS"][col].values, am[am.genotype == "WT"][col].values
        if len(x) < 2 or len(y) < 2:
            print(f"  {lab:36s} {col:10s} too few animals ({len(x)} v {len(y)})"); return
        d = (x.mean() - y.mean()) / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        print(f"  {lab:36s} {col:10s} AS {x.mean():.3f} WT {y.mean():.3f} d={d:+.2f} MWU p={stats.mannwhitneyu(x, y).pvalue:.3f} (n={len(x)}v{len(y)})")
    print("\nANIMAL-LEVEL AS vs WT (lower EMD/ratio = more stable)")
    for lab, sub in (("all matched cells", D), ("grid/border cells", D[D.gridborder]), ("other cells", D[~D.gridborder]),
                     ("top SI tertile", D[D.si >= D.si.quantile(2/3)]), ("bottom SI tertile", D[D.si <= D.si.quantile(1/3)])):
        for col in ("emd_match", "ratio", "excess"):
            cmpg(sub, col, f"{lab} (pairs={len(sub)})")


if __name__ == "__main__":
    main()
