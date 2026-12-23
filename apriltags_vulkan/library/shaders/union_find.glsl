// Lock-free union-find over parent[], which the includer declares; roots are the smallest index of their set.
// SLOT(n) is the entry of node n.
#ifndef SLOT
#define SLOT(n) (n)
#endif

// Path splitting using plain non-atomic stores: nodes on the walk are repointed to their
// grandparent; a lost race only leaves a longer path.
uint find(uint n) {
  uint p = parent[SLOT(n)];
  if (p != n) {
    uint prev = n;
    uint next = parent[SLOT(p)];
    while (p > next) {
      parent[SLOT(prev)] = next;
      prev = p;
      p = next;
      next = parent[SLOT(p)];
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
      uint old = atomicMin(parent[SLOT(b)], a);
      done = (old == b);
      merged = true;
      b = old;
    } else if (b < a) {
      uint old = atomicMin(parent[SLOT(a)], b);
      done = (old == a);
      merged = true;
      a = old;
    } else {
      done = true;
    }
  }
  return merged;
}
