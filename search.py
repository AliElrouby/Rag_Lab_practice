import heapq

import numpy as np


def unit_vectors(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors, dtype=float), where=norms > 0)


def exact_search(vectors, query, k):
    scores = vectors @ query  # A dot product of unit vectors is cosine similarity.
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(index), float(scores[index])) for index in order]


class HNSW:
    def __init__(self, vectors, m=4, seed=42):
        if m < 1:
            raise ValueError("M must be positive.")
        self.vectors = vectors
        self.layers = []
        self.entry = None
        rng = np.random.default_rng(seed)

        for index, vector in enumerate(vectors):
            level = int(rng.geometric(0.5)) - 1
            if level >= len(self.layers):
                self.layers.extend({} for _ in range(level + 1 - len(self.layers)))
                self.entry = index

            for layer in self.layers[:level + 1]:
                existing = list(layer)
                neighbors = []
                if existing:
                    nearest = exact_search(vectors[existing], vector, m)
                    neighbors = [existing[position] for position, _ in nearest]
                layer[index] = neighbors
                for neighbor in neighbors:
                    layer[neighbor].append(index)

    def search(self, query, k, ef):
        if self.entry is None:
            return []

        entry = self.entry
        score = float(self.vectors[entry] @ query)
        for layer in reversed(self.layers[1:]):
            while True:
                best = (score, -entry)
                for neighbor in layer[entry]:
                    candidate = (float(self.vectors[neighbor] @ query), -neighbor)
                    best = max(best, candidate)
                if best == (score, -entry):
                    break
                score, entry = best[0], -best[1]

        limit = max(k, ef)
        visited = {entry}
        candidates = [(-score, entry)]
        best_results = [(score, -entry)]

        while candidates:
            negative_score, index = heapq.heappop(candidates)
            if len(best_results) == limit and (-negative_score, -index) < best_results[0]:
                break

            for neighbor in self.layers[0][index]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                score = float(self.vectors[neighbor] @ query)
                candidate = (score, -neighbor)
                if len(best_results) < limit or candidate > best_results[0]:
                    heapq.heappush(candidates, (-score, neighbor))
                    heapq.heappush(best_results, candidate)
                    if len(best_results) > limit:
                        heapq.heappop(best_results)

        return [(-index, score) for score, index in sorted(best_results, reverse=True)[:k]]
