# This file contains the shared configuration settings of the project,
# such as video dimensions, preprocessing parameters, detection thresholds,
# and tracking settings. Its purpose is to keep all adjustable values
# in one place, making them easy to manage and modify.

# T2 — Grid Detection
GRID_MIN_ROWS = 8
GRID_MAX_ROWS = 16
GRID_MIN_COLS = 8
GRID_MAX_COLS = 16

DETECTION_MAX_SIDE = 640       
MIN_CONTOUR_AREA_RATIO = 0.02    
POLYGON_APPROX_EPSILON = 0.02    
PROVISIONAL_WARP_SIDE = 400     
SCORING_INNER_MARGIN = 0.03       
MIN_PERIODICITY_STRENGTH = 0.5    