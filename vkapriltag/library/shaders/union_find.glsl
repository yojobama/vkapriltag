// Lock-free union-find over Parent[], which the includer declares; roots are the smallest index of their set.
#ifndef SLOT
// Gives the entry of a node, the node itself unless the includer defines otherwise.
// n: the node's number.
#define SLOT(n) (n)
#endif

// Gives the root of a node, splitting the path with plain stores: walked nodes are repointed to their
// grandparent, and a lost race only leaves a longer path.
// n: the node.
uint Find(uint n) {
  uint p = Parent[SLOT(n)];
  if (p != n) {
    uint Prev = n;
    uint Next = Parent[SLOT(p)];
    while (p > Next) {
      Parent[SLOT(Prev)] = Next;
      Prev = p;
      p = Next;
      Next = Parent[SLOT(p)];
    }
    n = p;
  }
  return n;
}

// Joins the sets of two elements. Returns true if they were distinct, so the labelling has not converged yet.
// a: one element.
// b: the other.
bool DoUnion(uint a, uint b) {
  bool Merged = false;
  bool Done = false;
  while (!Done) {
    a = Find(a);
    b = Find(b);
    if (a < b) {
      uint Old = atomicMin(Parent[SLOT(b)], a);
      Done = (Old == b);
      Merged = true;
      b = Old;
    } else if (b < a) {
      uint Old = atomicMin(Parent[SLOT(a)], b);
      Done = (Old == a);
      Merged = true;
      a = Old;
    } else {
      Done = true;
    }
  }
  return Merged;
}
