"""Reproduction harness: rotating map/query splits averaged over permutations.

Ports the route tables, permutation generator, and averaging loop of the
development repo's ``generate_and_map_retrieval_test_rotating_map_seq.py`` (the
script that produced the paper's MapCLOVER table). The CODa test sequences are
grouped into routes; each permutation assigns whole-route sequence subsets to the
map (gallery) vs the query side. Metrics are averaged over the selected
permutations.

Difference from the dev script (intentional, see the port plan): features are
extracted once over the region-test set and the map/query split is applied in
memory by sequence, instead of re-running feature extraction per permutation.
Descriptors are deterministic under the eval transform, so the per-observation
features are identical; this avoids re-encoding the dataset N times.
"""

import itertools
import random

from map.evaluation import MetricAccumulator, breakout_groups, evaluate_queries

# CODa sequences grouped by route and traversal direction.
SEQUENCES_BY_ROUTE = {
    "gdc-f": [0, 5, 19],
    "gdc-b": [1, 3, 4, 18],
    "guad-f": [2, 7],
    "guad-b": [12, 21],
    "wcp-f": [10, 16, 20],
    "wcp-b": [6, 9, 11, 17],
}

# Routes with both traversal directions merged (the setting used for the paper).
SEQUENCES_BY_ROUTE_MERGED = {
    "gdc": [0, 5, 19, 1, 3, 4, 18],
    "guad": [2, 7, 12, 21],
    "wcp": [10, 16, 20, 6, 9, 11, 17],
}


def generate_train_test_split_permutations(min_train_per_route, min_test_per_route, use_merged):
    """Enumerate every (map_sequences, query_sequences) split.

    For each route, every subset of size ``[min_train_per_route, len -
    min_test_per_route]`` becomes the map side and its complement the query side;
    routes are then combined via cartesian product. Iteration order matches the
    dev script so seeded sampling selects the same permutations.
    """
    sequences_map = SEQUENCES_BY_ROUTE_MERGED if use_merged else SEQUENCES_BY_ROUTE

    permutations_by_route = {}
    for route, sequences in sequences_map.items():
        permutations_by_route[route] = []
        for i in range(min_train_per_route, len(sequences) + 1 - min_test_per_route):
            for train_seq in itertools.combinations(sequences, i):
                test_seq = [seq for seq in sequences if seq not in train_seq]
                permutations_by_route[route].append((train_seq, test_seq))

    unified = []
    for cross_route_perm in itertools.product(*permutations_by_route.values()):
        train_seq, test_seq = [], []
        for route_perm in cross_route_perm:
            train_seq.extend(route_perm[0])
            test_seq.extend(route_perm[1])
        unified.append((train_seq, test_seq))
    return unified


def select_permutations(all_permutations, max_permutations, seed=42):
    """Pick up to ``max_permutations`` permutations (seeded, matching the dev)."""
    if len(all_permutations) <= max_permutations:
        return all_permutations
    random.seed(seed)
    return random.sample(all_permutations, max_permutations)


def run_rotating_eval(features, sampler, make_scorer, permutations, progress=True):
    """Average retrieval metrics over map/query permutations.

    ``features`` is an :class:`map.feature_extraction.ExtractedFeatures` over the
    region-test set. ``sampler`` is a representation summary extractor.
    ``make_scorer(map_level_data)`` returns a fresh scorer for a built map. Returns
    a populated :class:`map.evaluation.MetricAccumulator`.
    """
    class_ids = sorted({int(c) for c in features.classes.tolist()})
    weather_ids = sorted({int(w) for w in features.weathers.tolist()})
    accumulator = MetricAccumulator(breakout_groups(class_ids, weather_ids))

    iterator = permutations
    if progress:
        from tqdm import tqdm

        iterator = tqdm(permutations, desc="permutations")

    for gallery_sequences, query_sequences in iterator:
        raw_map = features.build_object_map(sequence_filter=set(gallery_sequences))
        object_map = sampler.getRepresentativeSet(raw_map)
        scorer = make_scorer(object_map.map_level_data)
        queries = features.query_observations(sequence_filter=set(query_sequences))
        evaluate_queries(queries, object_map, scorer, accumulator)

    return accumulator
