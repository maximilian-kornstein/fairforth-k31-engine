"""Frozen allocations for the paired quality experiment. Class c costs c/2 bits."""
from typing import NamedTuple


class Allocation(NamedTuple):
    base: int
    high: int
    size: int

    def flags(self):
        return [str(self.base),str(self.high)] if self.base else []


# The higher class is assigned by measured decrease in squared error per column.
LOW = {"gate": Allocation(1,2437,1188608), "up": Allocation(1,2437,1188608),
       "down": Allocation(1,2088,1183872)}
MID = {"gate": Allocation(1,2903,1278016), "up": Allocation(1,2903,1278016),
       "down": Allocation(1,2488,1273408)}
# Kept only to reproduce the first, rejected allocation.
UNIFORM_446 = {"gate": Allocation(2,336,1472960), "up": Allocation(2,0,1408448),
               "down": Allocation(2,0,1403904)}
FULL_710 = {"gate": Allocation(3,3012,2674880), "up": Allocation(3,1960,2472576),
            "down": Allocation(4,0,2780160)}
WIDE_DOWN = Allocation(4,2457,3330368)
PROFILES = ("446","710")


def choose(profile, projection, width, old_size, uniform=False):
    if width not in (2560,3072) or old_size<=0 or old_size%64:
        raise ValueError("invalid published record")
    if profile=="446":
        if uniform and width==2560:
            return UNIFORM_446[projection]
        lo,hi = (1600000,1800000) if projection=="down" else (1150000,1300000)
        if width==3072 or old_size>=hi:
            return Allocation(0,0,old_size)  # retain the published bytes
        return (LOW if old_size<lo else MID)[projection]
    if profile=="710":
        if projection=="down" and width==3072:
            return WIDE_DOWN
        return FULL_710[projection]
    raise ValueError("invalid profile")
