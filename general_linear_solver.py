from logging_setup import logger
from plu_decomposition import plu_decomposition_in_place

from typing import Optional
import numpy as np

def paqlu_decomposition_in_place(A: np.ndarray, tol:float=1e-6):
    """
    Compute an in-place PAQ = LU decomposition of a rectangular matrix A with
    row and column pivoting. This is a stub: the function body is not
    implemented here, but the docstring fully specifies the interface,
    conventions, and expected behavior so an implementation can be written.

    Purpose and convention
    - For a given input matrix A (m-by-n), produce integer permutation vectors
      P (length m) and Q (length n) and overwrite A in place so that
      if A_original denotes the input before modification, then
          P_matrix @ A_original @ Q_matrix = L @ U,
      where P_matrix and Q_matrix are the permutation matrices associated
      with the vectors P and Q (see "Permutation vectors" below), L is an
      m-by-r lower trapezoidal matrix with unit diagonal in its leading r
      rows (where r = numerical rank), and U is an r-by-n upper trapezoidal
      matrix. The factors L and U are stored in the single array A as
      described in "Storage convention" below.

    Parameters
    ----------
    A : numpy.ndarray, shape (m, n)
        The input matrix to be decomposed. It will be modified in place to
        contain the L and U factors. A must be a two-dimensional contiguous
        numeric array (float or complex). The function does not allocate a
        separate output copy for the factorization results.

    Returns
    -------
    P : numpy.ndarray, shape (m,), dtype=int
        Row-permutation vector. The permutation vector uses zero-based
        indexing and satisfies
            A_original[P, :] == P_matrix @ A_original
        where P_matrix is the corresponding m-by-m permutation matrix.
        In words, row i of the permuted matrix is row P[i] of the original.

    Q : numpy.ndarray, shape (n,), dtype=int
        Column-permutation vector. The permutation vector uses zero-based
        indexing and satisfies
            A_original[:, Q] == A_original @ Q_matrix
        where Q_matrix is the corresponding n-by-n permutation matrix.
        In words, column j of the permuted matrix is column Q[j] of the original.

    A : numpy.ndarray, shape (m, n)
        The same array object that was passed in, modified in place so that
        it contains the L and U factors:
          - U is stored in the upper triangle (including the diagonal) of A
            in the first r rows used by the elimination.
          - The strict lower triangle of A contains the multipliers (entries
            of L below the unit diagonal). The unit diagonal of L is implicit
            and not stored (i.e., L[i,i] = 1 for i < r).
        The exact layout for rectangular shapes:
          - If m >= n (tall or square): U is n-by-n stored in rows 0..n-1,
            L is m-by-n with unit diagonal in its first n rows.
          - If m < n (wide): U is m-by-n stored in rows 0..m-1,
            L is m-by-m with unit diagonal in its first m rows.
        The numerical rank r is determined during elimination by pivot
        thresholding (see "Rank and tolerance" below).

    Notes on algorithm
    - The decomposition is computed by Gaussian elimination with:
        * row pivoting to avoid division by small numbers (partial pivoting),
        * column pivoting simulated via permutation vector Q so that pivot
          columns are moved before non-pivot columns (this is useful for
          identifying pivot columns and free variables).
    - Column pivoting should be implemented so that pivot columns are
      selected with a criterion analogous to partial pivoting on rows:
      choose a column that contains a sufficiently large pivot in the
      current working submatrix. This places "pivot columns" before
      "non-pivot (free) columns" in the order given by Q.
    - The routine must not allocate full dense permutation matrices P_matrix
      or Q_matrix; only the integer permutation vectors P and Q are returned.

    Rank and tolerance
    - The algorithm must decide when a pivot is numerically zero. An
      appropriate default is to compare |pivot| to tol = max(m,n) * eps * max_abs,
      where eps is machine precision and max_abs is the maximum absolute
      value in the current working submatrix. The implementation may accept a
      user-specified tolerance parameter; if not, it must document the
      default used.
    - The integer r (numerical rank) is the number of successful pivots
      performed; after r pivots the remaining columns are considered free.

    Complexity
    - Time: O(min(m,n) * m * n) in the dense case (standard Gaussian
      elimination complexity with pivoting).
    - Memory: O(1) extra beyond the input A and the two permutation vectors.

    Stability and usage
    - This routine is intended for exact-solve and nullspace computations on
      moderately sized dense matrices. For very large matrices or ill-conditioned
      problems, use a robust SVD-based method to compute nullspaces and
      least-squares solutions.
    - After calling this function, use the returned P, Q, and in-place A
      to form solutions, compute nullspace basis vectors, or to apply
      forward/back substitution.

    Exceptions
    - The function should raise a ValueError if A is not two-dimensional.
    - The function should raise TypeError if A's dtype is not a supported
      numeric type.

    Example (conceptual)
    - Suppose A0 is the original m-by-n array. After calling
          P, Q, A = paqlu_decomposition_in_place(A0)
      the client can interpret the factorization as:
          (permute rows by P) and (permute columns by Q) to get L and U
      i.e. A0[P, :][:, Q] == L @ U (modulo rounding).
    """
    return plu_decomposition_in_place(A, tol)


def forward_sub(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solves the square lower-triangular system Lx = b
    using forward substitution.
    Assumes all diagonal entries of L are nonzero.
    """
    logger.info("Entering forward_sub() . . .")
    logger.info(f"Passed in L:\n{str(L)}")
    logger.info(f"Passed in b:\n{str(b)}")
    r = L.shape[0]  # Number of rows
    x = np.zeros(r)
    for i in range(r):
      # Use all known entries of x, along with diagonal
      # entry of L, to get new entry of x
      x[i] = (b[i] - L[i,:i] @ x[:i]) / L[i,i]
    return x

def backward_sub(U: np.ndarray, b: np.ndarray, tol: float=1e-6) -> Optional[np.ndarray]:
    """Solves the square upper-triangular system Ux = b
    using backward substitution.
    If a pivot/diagonal entry is zero, checks for consistency
    in the given system.
    """
    r = U.shape[0]   # Number of rows 
    x = np.zeros(r)
    for i in reversed(range(r)):
      if np.abs(U[i,i]) >= tol:
        # Nonzero pivot:
        # Use all known entries of x, along with diagonal
        # entry of U, to get new entry of x
        x[i] = (b[i] - U[i,i:] @ x[i:]) / U[i,i]
      else:
        # Zero pivot:
        # Ensure consistency for the system so far.
        logger.info(f"Zero pivot in row {i} of U. Checking consistency")
        eq_difference = b[i] - U[i,i:] @ x[i:]
        if np.abs(eq_difference) >= tol:
          logger.info(f"Equations are inconsistent with x[{i}]=0. Aborting.")
          return None   # Returns None if there is no solution.
        else:
          logger.info(f"Equations are consistent with x[{i}]=0.")
    return x

def find_particular_solution(
  P: np.ndarray,
  Q: np.ndarray,
  L: np.ndarray,
  U: np.ndarray,
  b: np.ndarray,
  tol: float = 1e-6
) -> Optional[np.ndarray]:
    """Finds a particular solution (c) to Ax=b, where 
    A is decomposed using PAQ = LU.

    This is found by finding solutions for all pivot (basic)
    variables, and setting all free varibles to zero.

    Essentially, we solve Ax = b by noticing:
    A = P^T L U Q^T
    so we want to solve 
    Ax = (P^T L U Q^T)x = (P^T L) U (Q^T x) = b.

    The steps then become:
    (i)   Solve (P^T L) y = b <=> Ly = Pb for y
    (ii)  Fixing x_permuted := Q^T x, solve 
          U(Q^T x) = y <=> U (x_permuted) = y for x_permuted
    (iii) Find x = Qx_permuted

    At each step, mainly the pivot variables are treated;
    all free variables are added on as zeros in x_permuted 
    at the end of the vector before then transforming
    back to x.
    """
    logger.info("Entering find_particular_solution()...")
    # --- (0) Preprocessing ---
    # Get dimension (n) of solution vector, and rank of A (r) 
    r, n = U.shape
    m = L.shape[0]
    max_rank = min(m, n)

    # Edge case: zero rank - return vector of all zeros as particular solution 
    if r == 0:
      return np.zeros(n)
    
    # Get columns of U corresponding to pivot variables 
    # (should be first r columns by how PAQ=LU can be expected
    # to return its data).
    U_B = U[:,:r]

    # --- (i) Solve Ly = Pb for y ---
    # Solve for the first r rows (where r = rank(A)); the
    # rest of y are free variables.
    b_permuted = P @ b

    # Check for inconsistency (the non-y-pivot entries
    # of b should all be zeros for a consistent system)
    if r < max_rank and np.max(np.abs(b_permuted[r:])) > tol:
      logger.info("Inconsistent system found! (Nonzero entries in tail of permuted b).")
      return None
    
    logger.info(f"b = {str(b)}")
    logger.info(f"b_permuted = {str(b_permuted)}")
    y_pivot = forward_sub(L[:r,:r], b_permuted[:r])
    logger.info(f"y_pivot = {str(y_pivot)}")

    # --- (ii) Solve U (x_permuted) = y for x_permuted ---
    # Solve first for pivot variables (z): U_B z = y_pivot
    # (where U_B is the first r columns of U)
    # Solve using back substitution.
    logger.info(f"U_B = {str(U_B)}")
    x_permuted_pivot = backward_sub(U_B, y_pivot)
    logger.info(f"x_permuted_pivot = {str(x_permuted_pivot)}")
    
    # If the pivot system is inconsistent, return None
    if x_permuted_pivot is None:  
      return None
    
    # Construct the full x_permuted by putting pivot variables first,
    # and setting all free variables to zero
    x_permuted = np.hstack((x_permuted_pivot, np.zeros(n-r)))

    # --- (iii) Find c = Q x_permuted ---
    c = Q @ x_permuted    # This is the particular solution 
    return c 
   

def find_nullspace(
  Q: np.ndarray,
  L: np.ndarray,
  U: np.ndarray,
) -> np.ndarray:
    """Builds a nullspace matrix."""
    # Get needed dimensions
    r, n = U.shape
    m = L.shape[0]

    # Check for full rank matrix.
    if r == min(m,n):
      return np.zeros((n,0))    # Should be an array of size(n,0)
    
    # Matrix not full rank - find nullspace of U (which is nullspace of A)
    N = np.zeros((n,n-r))
    U_B = U[:,:r]
    U_F = U[:,r:]
    for i in range(n-r):
      # Set free variable x_i = 1, all other free variables 0
      # and solve for pivot variables in homogeneous system
      # Ux = 0
      n_i_permuted_pivot = backward_sub(U_B, -U_F[:,i])
      if n_i_permuted_pivot is None:
        logger.error("Inconsistent system in back substitution for null space. This is troublesome.")
        raise ValueError("Inconsistent system in back substitution for null space")
      n_i_permuted_free = np.zeros(n-r)
      n_i_permuted_free[i] = 1.
      n_i_permuted = np.hstack((n_i_permuted_pivot, n_i_permuted_free)) 

      # Make sure to permute variables in correct order.
      N[:,i] = Q @ n_i_permuted
    
    return N 


def solve(A, b):
    """
    Compute a parametric solution of the linear system A x = b in the form
        x = N @ xfree + c,
    where xfree is an arbitrary vector of free-variable parameters. This is
    a stub: the function body is not implemented here, but the docstring
    precisely specifies the inputs, outputs, conventions, and error behavior.

    Given
    - A: an m-by-n matrix,
    - b: a length-m vector (or m-by-k matrix for multiple right-hand sides),

    this function returns
    - N: an n-by(f) matrix whose columns form a basis for the nullspace of A,
         i.e., A @ N == 0 (up to numerical tolerance). Here f = n - r is
         the number of free variables and r is the numerical rank of A.
    - c: a length-n vector (or n-by-k matrix matching b's second dimension)
         that is a particular solution of A x = b, i.e., A @ c == b (within
         tolerance), provided the system is consistent.

    Parameters
    ----------
    A : numpy.ndarray, shape (m, n)
        Coefficient matrix of the linear system. A may be modified in place
        by the routine that computes an LU-like factorization; if the user
        wishes to preserve A, they should pass a copy.

    b : numpy.ndarray, shape (m,) or (m, k)
        Right-hand side vector (or multiple right-hand sides). Entries must
        be numeric and compatible with the dtype of A.

    Returns
    -------
    c : numpy.ndarray, shape (n,) or (n, k)
        A particular solution of A x = b. If multiple right-hand sides are
        provided (b shape (m,k)), c has shape (n,k). If the system is
        inconsistent (no solution), the function should raise a ValueError.
  
    N : numpy.ndarray, shape (n, f)
        Basis for the nullspace (homogeneous solutions) of A. If f == 0 (full
        column rank), N is an array with shape (n, 0). Columns of N are
        linearly independent and span {x : A @ x == 0}.

    Algorithm outline (implementation guidance)
    1. Compute a PAQ = LU decomposition of A using paqlu_decomposition_in_place
       (or an equivalent routine) to identify pivot columns and the numerical
       rank r. The function paqlu_decomposition_in_place should return the row
       and column permutation vectors P, Q and modify A in place to store L and U.
    2. Apply the same row permutations to b: b_permuted = b[P].
    3. Solve L y = b_permuted by forward substitution for the first r rows.
    4. Solve U z = y_prefix by back substitution for the pivot variables.
       If the system is inconsistent (e.g., a zero row in U corresponds to a
       nonzero entry in y), raise ValueError("inconsistent system").
    5. Construct a particular solution in the permuted variable ordering:
          x_perm = [z (pivot variables); 0 (free variables)]
       Because column permutation Q was used, place pivot and free variables
       into their original positions by applying the inverse permutation:
          c = inverse_permute_columns(x_perm, Q)
    6. Build a nullspace basis N by setting each free variable to 1 (one at a
       time) and solving the triangular system for pivot variables (similar to
       computing the reduced-column-echelon homogeneous solutions). Then map
       back through inverse column permutation Q so that each basis vector is
       expressed in the original variable ordering.

    Numerical tolerances
    - All comparisons to zero should use a tolerance based on machine
      precision, matrix norms, and the scale of the problem (see docstring
      of paqlu_decomposition_in_place for a recommended default).

    Edge cases and exceptions
    - If A has shape (0, n) or (m, 0) handle appropriately:
        * m == 0: any b must be empty; then any x is a solution -> choose c = 0,
          N = identity (n-by-n).
        * n == 0: only possible if b == 0; otherwise inconsistent.
    - If the system is inconsistent (no x satisfies A x = b within tolerance),
      raise ValueError("inconsistent system: A x = b has no solution").
    - If b has multiple right-hand sides, compute corresponding columns of c
      and return an N that is common for all right-hand sides.

    Complexity
    - Dominated by the cost of the decomposition: O(min(m,n) * m * n) time,
      plus O(m*n) for forward/back substitution steps.

    Examples (conceptual)
    - For a full-column-rank tall matrix (m >= n, rank = n), f = 0 and
      N has shape (n, 0). The routine computes the unique solution c = A^{-1} b
      via the LU factors.
    - For an underdetermined system (n > m, rank = r < n), f = n - r > 0,
      and the returned N provides a basis for the affine family of solutions.

    Returns
    -------
    N, c: numpy.ndarray, numpy.ndarray

    Notes
    - This stub assumes an implementation will rely on paqlu_decomposition_in_place.
    - The function should preserve shapes and dtypes consistently; if b is
      real and A is real, return real N and c; if complex, return complex types.
    """
    # Handle edge cases 
    m, n = A.shape 
    if m == 0 and n==0:   # Empty matrix 
      return np.zeros(0), np.zeros((0,0))
    elif m == 0:
      return np.zeros(n), np.eye(n)
    elif n == 0:
      if np.allclose(b, np.zeros_like(b)):
        return b, np.zeros((n,0))   # b=0 is only solution; no null space
      else:
        return None, None  # Inconsistent; no results.

    # Decompose A using PAQ = LU 
    P, Q, L, U = paqlu_decomposition_in_place(A)

    # Find a matrix N whose columns form a basis for the 
    # nullspace of A; that is, AN = 0.
    N = find_nullspace(Q, L, U)

    # Find a particular solution Ac = b using pivot variables,
    # setting all free variables to 0.
    c = np.zeros((n, b.shape[1]))
    for i in range(b.shape[1]):
      b_vec = b[:,i]
      logger.info(f"b_vec = {str(b_vec)}")
      c_vec = find_particular_solution(P, Q, L, U, b_vec)   # Returns NONE if no particular solution
      logger.info(f"c_vec = {str(c_vec)}")
      # If any inconsistency, return None! Otherwise, store as column
      if c_vec is None:
        return None, N
      else:
        c[:,i] = c_vec

    # Return in order (particular solution, nullspace basis)
    return c, N














   


