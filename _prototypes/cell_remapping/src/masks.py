import os, sys
import numpy as np
import re
import math
from scipy.spatial.distance import euclidean
from itertools import chain

PROJECT_PATH = os.getcwd()
sys.path.append(PROJECT_PATH)

from library.maps.map_utils import _interpolate_matrix, disk_mask
from _prototypes.cell_remapping.src.utils import _downsample

# adapted from https://gis.stackexchange.com/questions/436908/selecting-n-samples-uniformly-from-a-grid-points
def _sample_grid(ids, threshold=3):
    first = True
    valid = []

    # def _sample_pt(point, first, valid):
    for point in ids:
        if first:
            # print('first')
            valid.append([point[0], point[1]])
            first = False
        else:                    
            point = [point[0], point[1]]
            if any((euclidean(point, point_ok) < threshold for point_ok in valid)):
                # print('rejected')
                pass
            else:
                valid.append(point)

    return np.array(valid)


def generate_grid(arena_height, arena_width, spacing, is_hexagonal=False, is_cylinder=False):
    if is_hexagonal:
        hexagon_size = spacing / math.sqrt(3)
        num_columns = math.ceil(arena_width / (1.5 * hexagon_size))
        num_rows = math.ceil(arena_height / ((hexagon_size * math.sqrt(3))))

    else:
        num_columns = math.ceil(arena_width / spacing)
        num_rows = math.ceil(arena_height / spacing)
   
    if is_cylinder:
        radius_x = arena_width / 2
        radius_y = arena_height / 2
        # offset_x = (arena_width - num_columns * spacing) / 2  # Adjust the x-offset
        # offset_y = (arena_height - num_rows * spacing) / 2   
        # offset_y = offset_x
    else:
        radius_x = None
        radius_y = None
    
    offset_x = offset_y = 0

    if is_hexagonal:
        print(offset_x, offset_y, num_columns, num_rows, hexagon_size)
        columns = range(num_columns)
        rows = range(num_rows)
        grid = list(
            map(
                lambda row: list(
                    map(
                        lambda col: (
                            col * (1.5 * hexagon_size) + offset_x,
                            row * (hexagon_size * math.sqrt(3)) + ((col % 2) * (hexagon_size * math.sqrt(3) / 2)) + offset_y
                        ),
                        filter(
                            lambda col: not radius_x or math.sqrt(
                                ((col * (1.5 * hexagon_size) + offset_x) - radius_x) ** 2 +
                                ((row * (hexagon_size * math.sqrt(3))) + ((col % 2) * (hexagon_size * math.sqrt(3) / 2)) - radius_y) ** 2
                            ) <= radius_x,
                            columns
                        )
                    )
                ),
                rows
            )
        )
    else:
        columns = range(num_columns)
        rows = range(num_rows)
        grid = list(
            map(
                lambda row: list(
                    map(
                        lambda col: (
                            col * spacing + offset_x,
                            row * spacing + offset_y
                        ),
                        filter(
                            lambda col: not radius_x or math.sqrt(
                                ((col * spacing + offset_x) - radius_x) ** 2 +
                                ((row * spacing + offset_y) - radius_y) ** 2
                            ) <= radius_x,
                            columns
                        )
                    )
                ),
                rows
            )
        )

    return list(chain.from_iterable(grid))

            
def make_object_ratemap(object_location, new_size=16):
    #arena_height, arena_width = rate_map_obj.arena_size
    #arena_height = arena_height[0]
    #arena_width = arena_width[0]

    # rate_map, _ = rate_map_obj.get_rate_map(new_size=new_size)

    # (64, 64)
    y = new_size 
    x = new_size
    # print(y, x)
    # convert height/width to arrayswith 64 bins
    #height = np.arange(0,arena_height, arena_height/x)
    #width = np.arange(0,arena_width, arena_width/y)

    # make zero array same shape as true ratemap == fake ratemap
    arena = np.zeros((y,x))

    # if no object, zero across all ratemap
    if object_location == 'NO':
        # even everywehre
        # cust_arena = np.ones((y,x))
        # norm_arena = cust_arena / np.sum(cust_arena)

        # obj inn middle
        norm_arena = np.zeros((y,x))
        norm_arena[int(np.floor(y/2)), int(np.floor(x/2))] = 1
        return norm_arena, {'x':int(np.floor(y/2)), 'y':int(np.floor(y/2))}

    else:
        # if object, pass into dictionary to get x/y coordinates of object location
        # object_location_dict = {
        #     0: (y-1, int(np.floor(x/2))),
        #     90: (int(np.floor(y/2)), x-1),
        #     180: (0, int(np.floor(x/2))),
        #     270: (int(np.floor(y/2)), 0)
        # }

        object_location_dict = {
            0: (0,int(np.floor(x/2))),
            90: (int(np.floor(y/2)),y-1),
            180: (y-1,int(np.floor(x/2))),
            270:  (int(np.floor(y/2)),0)
        }

        id_y, id_x = object_location_dict[object_location]

        # get x and y ids for the first bin that the object location coordinates fall into
        #id_x = np.where(height <= object_pos[0])[0][-1]
        #id_y = np.where(width <= object_pos[1])[0][-1]
        # id_x_small = np.where(height < object_pos[0])[0][0]



        # cts_x, _ = np.histogram(object_pos[0], bins=height)
        # cts_y, _ = np.histogram(object_pos[1], bins=width)

        # id_x = np.where(cts_x != 0)[0]
        # id_y = np.where(cts_y != 0)[0]
        # print(arena_height, arena_width, height, width, object_pos, id_x, id_y)

        # set that bin equal to 1

        arena[id_y, id_x] = 1

        # print(np.max(rate_map), np.max(rate_map)-np.min(rate_map), np.min(rate_map), np.sum(rate_map))
        # arena[id_x, id_y] = np.sum(rate_map)

        # print(arena)

        return arena, {'x':id_x, 'y':id_y}


def binary_mask(curr_labels, label_id, disk_ids, cylinder):
    #     # TAKE ONLY MAIN FIELD --> already sorted by size
    row, col = np.where(curr_labels == label_id)
    field_ids = np.array([row, col]).T
    if cylinder:
        # take ids that are both in disk and in field
        print('IT IS A CYLINDER, TAKING ONLY IDS IN FIELD AND IN DISK')
        field_disk_ids = np.array([x for x in field_ids if x in disk_ids])
    else:
        field_disk_ids = field_ids
    curr_masked = np.zeros((curr_labels.shape))
    curr_masked[field_disk_ids[:,0], field_disk_ids[:,1]] = 1
    return curr_masked, field_disk_ids
                                        

def flat_disk_mask(rate_map):
    masked_rate_map = disk_mask(rate_map)
    # masked_rate_map.data[masked_rate_map.mask] = 0
    # masked_rate_map.data[masked_rate_map.mask] = np.nan
    # print(np.unique(masked_rate_map.data))
    # return  masked_rate_map.data
    copy = np.copy(rate_map).astype(np.float32)
    copy[masked_rate_map.mask] = np.nan
    return copy
    # return masked_rate_map



# Apply disk mask ratemap
def apply_disk_mask(rate_map, settings, cylinder):
    if cylinder:
        curr = flat_disk_mask(rate_map)
        if settings['downsample']:
            curr_ratemap = _downsample(rate_map, settings['downsample_factor'])
            curr_ratemap = flat_disk_mask(curr_ratemap)
        else:
            curr_ratemap = curr
        row, col = np.where(~np.isnan(curr_ratemap))
        disk_ids = np.array([row, col]).T
    else:
        curr = rate_map
        if settings['downsample']:
            curr_ratemap = _downsample(rate_map, settings['downsample_factor']) 
        else:
            curr_ratemap = curr
        disk_ids = None

    return curr, curr_ratemap, disk_ids


# ---------------------------------------------------------------------------------------------------------------
# LEC re-analysis additions (2026-12-18). New functions only; nothing above is changed.
# ---------------------------------------------------------------------------------------------------------------

LEC_REFERENCE_POINTS = [0, 45, 90, 135, 180, 225, 270, 315, 'NO']
LEC_INBETWEEN_POINTS = (45, 135, 225, 315)


def reference_point_rowcol(var, new_size):
    """(row, col) of a reference point on an n x n map, in bin-index units (bin centre = integer index).

    0/90/180/270/'NO' are exactly the bins of make_object_ratemap (0 = row 0 = max y after read_pos's y-flip,
    90 = col n-1, 180 = row n-1, 270 = col 0, 'NO' = (floor(n/2), floor(n/2))).
    45/135/225/315 (in-between control, Andrew's analysis reconstructed) lie on the SAME circle as the four
    object points: centre = map centre ((n-1)/2, (n-1)/2) in index units (the disk_mask centre), radius = the
    distance from that centre to the 0-deg bin (sqrt(((n-1)/2)^2 + 0.5^2) = 15.508 bins for n = 32; all four
    object bins share it), angle clockwise from 'up' (0) towards 'right' (90). They are continuous positions
    (not snapped to a bin centre).
    """
    if var in (0, 90, 180, 270, 'NO'):
        _, pos = make_object_ratemap(var, new_size=new_size)
        return float(pos['y']), float(pos['x'])
    if var not in LEC_INBETWEEN_POINTS:
        raise ValueError('unknown reference point {}'.format(var))
    c = (new_size - 1) / 2.0
    r0, c0 = reference_point_rowcol(0, new_size)
    radius = math.hypot(r0 - c, c0 - c)
    th = math.radians(var)
    return c - radius * math.cos(th), c + radius * math.sin(th)


def reference_point_cm(var, new_size, arena_size):
    """(obj_y, obj_x) in cm in the frame of _get_ratemap_bucket_midpoints: y = distance from the top edge (row 0),
    x = distance from the left edge (col 0). For 0/90/180/270/'NO' this is exactly _check_object_coords on the
    bucket midpoints (what remapping.py uses); in-between points use the same formula (i * step + step / 2) at
    their continuous (row, col)."""
    from _prototypes.cell_remapping.src.utils import _get_ratemap_bucket_midpoints, _check_object_coords
    h, w = arena_size
    h = float(np.ravel([h])[0]); w = float(np.ravel([w])[0])
    if var in (0, 90, 180, 270, 'NO'):
        _, pos = make_object_ratemap(var, new_size=new_size)
        hm, wm = _get_ratemap_bucket_midpoints((h, w), new_size, new_size)
        obj_x, obj_y = _check_object_coords(pos, hm, wm)
        return obj_y, obj_x
    r, c = reference_point_rowcol(var, new_size)
    hs = h / new_size; ws = w / new_size
    return r * hs + hs / 2, c * ws + ws / 2


def generate_grid_yx(arena_height, arena_width, spacing, is_hexagonal=False, is_cylinder=False):
    """Null grid for the fixed arm, returned as (y, x) pairs - the order single_point_wasserstein(...,
    use_pos_directly=True) reads (obj_y = p[0], obj_x = p[1]).

    The original generate_grid returns (x, y) pairs (x spans the width) that remapping.py feeds in as (y, x), so the
    grid is transposed whenever arena height != width, and its disk clip (circle of radius W/2 centred at (W/2, H/2))
    is not the map's disk. Here: same hexagonal/rectangular lattice as generate_grid, clipped to the ellipse
    inscribed in [0, W] x [0, H] (the region flat_disk_mask keeps on the rate map), then swapped to (y, x).
    """
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        pts = np.asarray(generate_grid(arena_height, arena_width, spacing, is_hexagonal=is_hexagonal, is_cylinder=False), dtype=float)
    if is_cylinder:
        a = arena_width / 2.0; b = arena_height / 2.0
        keep = ((pts[:, 0] - a) / a) ** 2 + ((pts[:, 1] - b) / b) ** 2 <= 1.0
        pts = pts[keep]
    return [(p[1], p[0]) for p in pts]
                    
