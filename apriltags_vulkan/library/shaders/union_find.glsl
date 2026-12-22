// Lock-free union-find over parent[], which the includer declares; roots are the smallest index of their set.

// Path splitting using plain non-atomic stores: nodes on the walk are repointed to their
// grandparent; a lost race only leaves a longer path.
uint find(uint n) {
  uint p = parent[n];
  if (p != n) {
    uint prev = n;
    uint next = parent[p];
    while (p > next) {
      parent[prev] = next;
      prev = p;
      p = next;
      next = parent[p];
    }
    n = p;
  }
  return n;
}

// Returns true if the two elements were in distinct components (i.e. this
// call performed real work and the labelling has not converged yet).
bool doUnion(uint a, uint b) {
  bool merged = false;
  bool done = false;
  while (!done) {
    a = find(a);
    b = find(b);
    if (a < b) {
      uint old = atomicMin(parent[b], a);
      done = (old == b);
      merged = true;
      b = old;
    } else if (b < a) {
      uint old = atomicMin(parent[a], b);
      done = (old == a);
      merged = true;
      a = old;
    } else {
      done = true;
    }
  }
  return merged;
}
