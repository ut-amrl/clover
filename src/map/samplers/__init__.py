"""Representation summary functions (``f_sum``): reduce all observations of an
object instance into a bounded representative set.

- ``content_clustering`` — k-means on appearance descriptors; cluster centers are
  the representative set. This is MapCLOVER's summary function.
- ``random`` — keep a random subset of observations (baseline).
- ``single_avg`` — average all observations into one descriptor (baseline).
"""
