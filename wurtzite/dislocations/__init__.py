"""
Dislocations.

- the classical (Love) displacement field of a set of dislocations:
  `displace_love` and friends (`_love.py`);
- the iterative insertion of a dislocation into a lattice that already holds
  others, Eq. (30) of the 2026 paper: `displace2` (`insertion.py`, on top of
  `iterative.py`);
- moving an inserted dislocation along its glide line: `move_dislocation`
  (`insertion.py`, on top of `move.py`).
"""
from wurtzite.dislocations._love import *
from wurtzite.dislocations._love import (
    _assert_is_vector, _normalize, _get_rotation_tensor,
    RADIUS_FACTOR, NU, BETA_ONES,
)
from wurtzite.dislocations.insertion import (
    Insertion, displace2, move_dislocation,
)
