#pragma once

#include <cmath>
#include <cstdio>

// Minimal assertion helpers: a failed check prints its location and the run exits non-zero.
namespace testcheck {
// Returns the run's count of failed checks, which the caller may change.
inline int &Failures() {
  static int s_Failures = 0;
  return s_Failures;
}
}  // namespace testcheck

// Prints the location and counts a failure when a condition is false.
// cond: the expression that must be true.
#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
      ++testcheck::Failures();                                                     \
    }                                                                              \
  } while (0)

// Prints the location and both values and counts a failure when two numbers differ by more than a tolerance, or when
// one is not a number.
// a: the value found.
// b: the value expected.
// tol: the largest difference allowed.
#define CHECK_NEAR(a, b, tol)                                                                   \
  do {                                                                                          \
    const double va_ = (a), vb_ = (b), vt_ = (tol);                                             \
    if (!(std::fabs(va_ - vb_) <= vt_)) {                                                       \
      std::printf("FAIL %s:%d: %s = %.9g, expected %.9g +- %.3g\n", __FILE__, __LINE__, #a, va_, vb_, vt_); \
      ++testcheck::Failures();                                                                  \
    }                                                                                           \
  } while (0)
