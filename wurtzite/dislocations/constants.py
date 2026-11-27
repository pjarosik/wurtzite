from wurtzite.dislocations.gpu import xp

NU = 0.35
BETA_ONES = xp.eye(3)  # Jedynka 3x3
DIMS = 3  # Liczba wymiarow (x, y, z)
DIS_TOLERANCE = 1e-1
N_GLIDE_PLANE_POINTS = 10000