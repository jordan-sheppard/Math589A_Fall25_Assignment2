from logging_setup import logger
from typing import Optional
import numpy as np

def plu_decomposition_full(
    A: np.ndarray,
    tol:float=1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the PAQ = LU decomposition of an arbitrary
    matrix A.
    """
    m, n = A.shape
    max_possible_rank = min(m,n)
    r = max_possible_rank
    logger.info(f"Number of iterations = {r}")

    # Initialize full matrices
    P = np.eye(m)
    L = np.zeros((m,m))
    U = A.copy()        # TODO: Get rid of copy and do in place
    Q = np.eye(n)
    logger.info(f"Initial P:\n{str(P)}")
    logger.info(f"Initial Q:\n{str(Q)}")
    logger.info(f"Initial L:\n{str(L)}")
    logger.info(f"Initial U:\n{str(U)}")

    # Go through Algorithm 4.7 (PA=LU) with column pivoting
    k = 0
    while k < r:
        logger.info(f"Starting iteration k = {k}.")
        
        # Find the pivot element in the k'th column
        pivot = np.max(np.abs(U[k:, k]))        # Absolute value of biggest (pivot) entry
        row = np.argmax(np.abs(U[k:, k])) + k     # Index of row of pivot entry in this column (partial pivoting)
        col = k                                   # Index of column of pivot entry (currently, column k)
        logger.info(f"Column k = {k} of U:\n{str(U[k:,k])}")
        logger.info(f"Pivot Value = {pivot}")
        
        # If we have a zero pivot, check if any columns to right have
        # non-zero pivot
        if pivot < tol:   # Do full pivoting at this step - find largest element in remaining submatrix
            if k == n-1:            # Remaining submatrix is empty
                logger.info("No more nonzero pivots exist! Exiting gaussian elimination loop...")
                r -= 1      # Only one zero column - rank is full rank minus 1
                break
            logger.info(f"No nonzero pivot found in column k={k}. Searching remaining submatrix...")
            row, col = np.unravel_index(np.argmax(np.abs(U[k:, k+1:])), U[k:, k+1:].shape) + np.array([k,k+1])   
            new_pivot = np.abs(U[row,col])
            logger.info(f"Largest entry absolute value is {new_pivot } found at row r = {row} and column c = {col}.")
            if new_pivot < tol:
                r = k       # This column and all past are all zeros. So we have no more pivots.
                logger.info("No more nonzero pivots exist! Exiting gaussian elimination loop...")
                break
        
        # If needed, reorder the pivot column to be the current column
        logger.info(f"Pivot row is r = {row}.")
        logger.info(f"Pivot column is c = {col}.")
        if col != k:
            logger.info(f"Swapping columns c = {col} and k = {k}.")
            Q[:, [k, col]] = Q[:, [col, k]]
            U[:, [k, col]] = U[:, [col, k]]
            logger.info(f"P after column swap:\n{str(P)}")
            logger.info(f"Q after column swap:\n{str(Q)}")
            logger.info(f"L after column swap:\n{str(L)}")
            logger.info(f"U after column swap:\n{str(U)}")
        if row != k:
            logger.info(f"Swapping rows r={row} and k={k}.")
            P[[k, row], :] = P[[row, k], :]
            U[[k, row], :] = U[[row, k], :]
            L[[k, row], :k] = L[[row, k], :k]
            logger.info(f"P after row swap:\n{str(P)}")
            logger.info(f"Q after row swap:\n{str(Q)}")
            logger.info(f"L after row swap:\n{str(L)}")
            logger.info(f"U after row swap:\n{str(U)}")
        
        # Now, subtract off the pivot row (k) from rows below it in U
        L[k+1:,k] = U[k+1:,k] / U[k,k]                      # Coefficients to multiply k'th row by
        logger.info(f"Coefficients for row subtraction:\n{L[k+1:,k]}")
        logger.info(f"L after inserting row subtraction coefficients:\n{L}")

        U[k+1:,k:] -= L[k+1:,k][:,np.newaxis] * U[k,k:]     # Actual subtraction of k'th row from other rows
        logger.info(f"U after row subtraction:\n{U}")

        logger.info(f"P after iteration {k}:\n{str(P)}")
        logger.info(f"Q after iteration {k}:\n{str(Q)}")
        logger.info(f"L after iteration {k}:\n{str(L)}")
        logger.info(f"U after iteration {k}:\n{str(U)}")

        # Move on to next iteration
        k += 1

    # Set diagonal elements of L to 1 
    logger.info("Outer algorithm loop terminated.")
    logger.info("Setting diagonal elements of L to 1.")
    L += np.eye(m)
    
    # Resize matrices to have correct shape 
    logger.info(f"Computed rank is r = {r} (max possible rank is {max_possible_rank})")
    L = L[:, :r]             # L should be mxr (r can be zero here)
    U = U[:r, :]             # U should be rxn (r can be zero here)
    logger.info(f"Final P:\n{P}")
    logger.info(f"Final Q:\n{Q}")
    logger.info(f"Final L:\n{L}")
    logger.info(f"Final U:\n{U}")
    return P, Q, L, U



def plu_decomposition_in_place(A: np.ndarray):
    pass
    # Note: P must be a vector, not array
    # return P, Q, A
