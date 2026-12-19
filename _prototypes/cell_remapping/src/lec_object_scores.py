"""Object-EMD scores for one unit x session (LEC re-analysis, 2026-12-18).

Port of the object block of remapping.py::compute_remapping (L143-374, hasObject=True) plus the blob step of
processing.py::_aggregate_cell_info (L78-103), restructured to take one rate map at a time so it can run on the
production sort (compute_remapping needs a full NSK Study with matched cut files and LEC_naming's hard-coded
paths). The arithmetic is the lab code's: map_blobs, _sort_filter_centroids_by_field_size, flat_disk_mask,
binary_mask, generate_grid, get_vector_from_map, compute_cumulative_blob_stats, _copy_labels are imported; the EMD
to a point is single_point_wasserstein_many (vectorised single_point_wasserstein, equality tested).

Every deviation from remapping.py is behind a flag in FIXES; paper_identical = all flags False reproduces the
original block. The reference points are LEC_REFERENCE_POINTS (0/45/.../315/'NO'); the original scores only
0/90/180/270/'NO' - the in-between points are extra columns and do not change the others.
"""
import contextlib
import io
import sys
import types

import numpy as np

from library.maps.map_blobs import map_blobs
from _prototypes.cell_remapping.src.masks import (flat_disk_mask, binary_mask, generate_grid, generate_grid_yx,
                                                  reference_point_cm, make_object_ratemap, LEC_REFERENCE_POINTS)
from _prototypes.cell_remapping.src.utils import _sort_filter_centroids_by_field_size, _copy_labels
from _prototypes.cell_remapping.src.wasserstein_distance import single_point_wasserstein_many


def _import_stats():
    """stats.py imports pyemd / xlsxwriter / statsmodels at module level (unused by the functions needed here).
    If they are missing from the environment, register empty placeholder modules so the import succeeds."""
    for name in ('pyemd', 'xlsxwriter', 'statsmodels', 'statsmodels.api'):
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            if name == 'pyemd':
                def emd(*a, **k):
                    raise RuntimeError('pyemd placeholder: not installed')
                m.emd = emd
            sys.modules[name] = m
            if name == 'statsmodels.api':
                sys.modules['statsmodels'].api = m
    from _prototypes.cell_remapping.src import stats as _stats
    return _stats


_stats = _import_stats()
get_vector_from_map = _stats.get_vector_from_map
compute_cumulative_blob_stats = _stats.compute_cumulative_blob_stats

PAPER_SETTINGS = dict(ratemap_dims=(32, 32), smoothing_factor=3, normalizeRate=True, spacing=2, hexagonal=True,
                      downsample=False, downsample_factor=1,
                      object_scores=['whole', 'field', 'binary', 'centroid', 'spike_density'])

FIXES_OFF = dict(fix_area=False, centroid_null_per_point=False, centroid_cm=False, grid_yx=False,
                 spike_density_frame=False, total_rate_nansum=False)
FIXES_ON = {k: True for k in FIXES_OFF}


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _f(v):
    return float(np.ravel([v])[0])


def null_grid(arena_size, settings, fixes, cylinder=True):
    h, w = _f(arena_size[0]), _f(arena_size[1])
    if fixes['grid_yx']:
        return generate_grid_yx(h, w, settings['spacing'], is_hexagonal=settings['hexagonal'], is_cylinder=cylinder)
    # original: (x, y) pairs consumed as (y, x) by single_point_wasserstein(use_pos_directly=True) (remapping L196, L239)
    return _quiet(generate_grid, h, w, settings['spacing'], is_hexagonal=settings['hexagonal'], is_cylinder=cylinder)


def find_fields(rate_map, arena_size, settings, fixes, cylinder=True):
    """processing.py::_aggregate_cell_info L86-103: disk-masked map, map_blobs (retry nofilter), sort/filter."""
    masked = flat_disk_mask(rate_map) if cylinder else rate_map
    # map_blobs gets the unmasked map and applies custom_flat_disk_mask itself (as when it is handed the
    # SpatialSpikeTrain2D); pass a copy because that mask writes zeros into its input.
    kw = dict(smoothing_factor=settings['smoothing_factor'], cylinder=cylinder, downsample=settings['downsample'],
              downsample_factor=settings['downsample_factor'])
    image, n_labels, labels, centroids, field_sizes = map_blobs(np.array(rate_map, copy=True), **kw)
    if len(np.unique(labels)) == 1:
        image, n_labels, labels, centroids, field_sizes = map_blobs(np.array(rate_map, copy=True), nofilter=True, **kw)
    labels, centroids, field_sizes = _quiet(_sort_filter_centroids_by_field_size, masked, field_sizes, labels,
                                            centroids, (_f(arena_size[0]), _f(arena_size[1])), fix_area=fixes['fix_area'])
    return labels, centroids, field_sizes


def score_session(rate_map, arena_size, spike_x, spike_y, object_location, pos_extent, settings=PAPER_SETTINGS,
                  fixes=FIXES_OFF, variations=LEC_REFERENCE_POINTS, grid=None, cylinder=True):
    """Object-EMD rows for one unit x session.

    rate_map: normalised n x n map from HaftingRateMap.get_rate_map(new_size=(n, n)) (unmasked).
    arena_size: (height, width) cm (SpatialSpikeTrain2D.arena_size; 2R x 2R with a per-day map_frame). spike_x/spike_y:
    spike positions used for the map (SpatialSpikeTrain2D.spike_x/.spike_y). pos_extent: (min_x, max_x, min_y, max_y)
    the map was binned on (map_frame, or the track min/max); only used by the spike_density_frame fix.
    object_location: 0/90/180/270/'NO'/None.
    Returns a list of dicts (one per score x field, as the paper's obj_remapping table).
    """
    h, w = _f(arena_size[0]), _f(arena_size[1])
    arena = (h, w)
    n = rate_map.shape[0]
    # remapping L147: apply_disk_mask (cylinder forced True for LEC; downsample False)
    curr = flat_disk_mask(rate_map) if cylinder else np.asarray(rate_map)
    curr_ratemap = curr
    row, col = np.where(~np.isnan(curr_ratemap))
    disk_ids = np.array([row, col]).T
    y, x = curr.shape
    bin_area = h / y * w / x

    labels, centroids, field_sizes = find_fields(rate_map, arena, settings, fixes, cylinder)
    labels_copy, c_count = _copy_labels(labels, curr)
    cumulative_coverage, cumulative_area, cumulative_rate = compute_cumulative_blob_stats(labels_copy, curr)
    if grid is None:
        grid = null_grid(arena, settings, fixes, cylinder)
    grid = list(grid)

    obj_cm = {v: reference_point_cm(v, n, arena) for v in variations}   # (obj_y, obj_x)
    true_pos = None
    if object_location is not None:
        _, true_pos = make_object_ratemap(object_location, new_size=n)

    # spike positions for spike_density (remapping L268-279)
    sx = np.asarray(spike_x, dtype=float).ravel().copy()
    sy = np.asarray(spike_y, dtype=float).ravel().copy()
    if fixes['spike_density_frame']:
        # map frame, through the same transform as the rate map: NSK bins with bin centres at
        # linspace(max_y, min_y, n) / linspace(min_x, max_x, n), i.e. continuous index = (max_y - y) * (n-1) / (max_y-min_y);
        # the EMD cm frame (bucket midpoints, reference points) puts index i at (i + 0.5) * H / n.
        min_x, max_x, min_y, max_y = pos_extent
        ri = (max_y - sy) * (n - 1) / (max_y - min_y)
        ci = (sx - min_x) * (n - 1) / (max_x - min_x)
        dens_y = (ri + 0.5) * h / n
        dens_x = (ci + 0.5) * w / n
    else:
        # original: shift each axis by |min| of the SPIKE positions (not the track) and keep y pointing up, so
        # the frame is flipped vertically relative to the rate map / object coordinates
        if len(sx) and np.min(sx) < 0:
            sx += np.abs(np.min(sx))
        if len(sy) and np.min(sy) < 0:
            sy += np.abs(np.min(sy))
        dens_y, dens_x = sy, sx
    curr_pts = np.array([dens_y, dens_x]).T

    hs, ws = h / y, w / x
    rows = []
    unq_labels = np.unique(labels)[1:]
    for obj_score in settings['object_scores']:
        for lid in range(len(unq_labels)):
            label_id = unq_labels[lid]
            if lid != 0 and obj_score in ('whole', 'spike_density'):
                continue
            out = {}
            resampled = None
            for var in variations:
                obj_y, obj_x = obj_cm[var]
                pt = [(obj_y, obj_x)]
                if obj_score == 'whole':
                    obj_wass = single_point_wasserstein_many(pt, curr_ratemap, arena, ids=disk_ids)[0]
                    if resampled is None:
                        resampled = single_point_wasserstein_many(grid, curr_ratemap, arena, ids=disk_ids)
                    vec = get_vector_from_map(curr, arena, y, x, obj_y, obj_x, 'whole')
                elif obj_score == 'field':
                    r_, c_ = np.where(labels == label_id)
                    field_ids = np.array([r_, c_]).T
                    field_disk_ids = np.array([p for p in field_ids if p in disk_ids]) if cylinder else field_ids
                    obj_wass = single_point_wasserstein_many(pt, curr_ratemap, arena, ids=field_disk_ids)[0]
                    if resampled is None:
                        resampled = single_point_wasserstein_many(grid, curr_ratemap, arena, ids=field_disk_ids)
                    vec = get_vector_from_map(centroids, arena, y, x, obj_y, obj_x, 'field')
                elif obj_score == 'spike_density':
                    if len(curr_pts) == 0:
                        obj_wass, resampled = np.nan, np.full(len(grid), np.nan)
                        vec = (np.nan, np.nan, (obj_y, obj_x), (np.nan, np.nan))
                    else:
                        obj_wass = single_point_wasserstein_many(pt, None, arena, density=True, density_map=curr_pts)[0]
                        if resampled is None:
                            resampled = single_point_wasserstein_many(grid, None, arena, density=True, density_map=curr_pts)
                        vec = get_vector_from_map([dens_y, dens_x], arena, y, x, obj_y, obj_x, 'spike_density')
                elif obj_score == 'binary':
                    curr_masked, field_disk_ids = _quiet(binary_mask, labels, label_id, disk_ids, cylinder)
                    obj_wass = single_point_wasserstein_many(pt, curr_masked, arena, ids=field_disk_ids)[0]
                    if resampled is None:
                        resampled = single_point_wasserstein_many(grid, curr_masked, arena, ids=field_disk_ids)
                    vec = get_vector_from_map(curr_masked, arena, y, x, obj_y, obj_x, 'binary')
                elif obj_score == 'centroid':
                    main_centroid = centroids[lid]
                    if fixes['centroid_cm']:
                        # centroids are in bin units (map_blobs / cv2); convert to cm like the bucket midpoints
                        cy, cx = main_centroid[0] * hs + hs / 2, main_centroid[1] * ws + ws / 2
                    else:
                        cy, cx = main_centroid[0], main_centroid[1]     # original: cm minus bins (L309)
                    obj_wass = np.linalg.norm(np.array((obj_y, obj_x)) - np.array((cy, cx)))
                    if resampled is None or fixes['centroid_null_per_point']:
                        # original computes this once, at the first reference point (0 deg), and reuses it (L311-312)
                        g = np.asarray(grid, dtype=float).reshape(-1, 2)
                        resampled = np.sqrt((obj_y - g[:, 0]) ** 2 + (obj_x - g[:, 1]) ** 2)
                    vec = get_vector_from_map(main_centroid, arena, y, x, obj_y, obj_x, 'centroid')
                quantile = (np.asarray(resampled) < obj_wass).mean()
                mag, angle, pt1, pt2 = vec
                out['obj_wass_' + str(var)] = float(obj_wass)
                out['obj_q_' + str(var)] = float(quantile)
                out['obj_vec_' + str(var)] = str([tuple(float(v) for v in np.ravel(pt1)), tuple(float(v) for v in np.ravel(pt2)), float(mag), float(angle)])

            val_r, val_c = np.where(labels == label_id)
            total_rate = np.nansum(curr) if fixes['total_rate_nansum'] else np.sum(curr)
            out.update(score=obj_score, field_id='all' if obj_score in ('whole', 'spike_density') else int(label_id),
                       field_count=int(c_count), field_peak_rate=float(np.max(curr[val_r, val_c])),
                       total_rate=float(total_rate), field_coverage=len(val_r) / len(np.where(~np.isnan(curr))[0]),
                       field_area=int(len(val_r)), field_rate=float(np.sum(curr[val_r, val_c])),
                       cumulative_coverage=cumulative_coverage, cumulative_area=cumulative_area,
                       cumulative_rate=float(cumulative_rate), bin_area=bin_area,
                       obj_pos=None if true_pos is None else (true_pos['x'], true_pos['y']),
                       arena_size=(h, w), cylinder=cylinder, ratemap_dims=curr.shape,
                       spacing=settings['spacing'], hexagonal=settings['hexagonal'], sample_size=len(grid),
                       downsample_factor=settings['downsample_factor'] if settings['downsample'] else 1)
            rows.append(out)
    return rows
