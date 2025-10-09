import numpy as np
from plu_decomposition import plu_decomposition_in_place

def test_full_decomp_square_no_swaps():
    L = np.tril(np.ones((3,3)))
    U = np.triu(np.ones((3,3)))
    A = L @ U 

    P1, Q1, L1, U1 = plu_decomposition_in_place(A)
    assert np.allclose(L1, L), "L incorrect"
    assert np.allclose(U1, U), "U incorrect"
    assert np.allclose(P1, np.eye(3)), "P incorrect"
    assert np.allclose(Q1, np.eye(3)), "Q incorrect"


def test_full_decomp_square_row_swaps():
    L = np.tril(np.ones((3,3)))
    U = np.triu(np.ones((3,3)))
    P = np.fliplr(np.eye(3))        # antidiagional identity matrix
    Q = np.eye(3)
    A = np.linalg.inv(P) @ L @ U    # PAQ = PA(I) = PA = LU  =>  A = P^{-1}LU

    P1, Q1, L1, U1 = plu_decomposition_in_place(A)
    assert np.allclose(P1 @ A @ Q1, L1 @ U1), "Incorrect decomposition"

def test_singular_square_matrix():
    A = np.array(
        [[1., 2., 3.],
        [0., 0., 0.],
        [4., 5., 6.]]
    )
    P, Q, L, U = plu_decomposition_in_place(A)
    assert np.allclose(P @ A @ Q, L @ U)


def test_rectangular_matrices():
    A = np.array(
        [[1., 1., 0., 1.],
        [1., 2., 0., 2.],
        [1., 2., 0., 3.]]
    )
    P, Q, L, U = plu_decomposition_in_place(A)
    assert np.allclose(P @ A @ Q, L @ U)

    C = np.array(
        [[1., 1., 2., 1.],
        [1., 2., 2., 2.],
        [1., 2., 2., 3.]]
    )
    P, Q, L, U = plu_decomposition_in_place(C)
    assert np.allclose(P @ C @ Q, L @ U)


    B = np.array(
        [[3., 0., 0.],
        [0., 0., 0.],
        [0., 0., 2.],
        [0., 0., 4.],
        [5., 0., 1.]]
    )
    P, Q, L, U = plu_decomposition_in_place(B)
    assert np.allclose(P @ B @ Q, L @ U)

    D = np.array(
        [[3., 0., 0.],
        [0., 0., 0.],
        [0., 0., 2.],
        [0., 0., 4.],
        [5., 2., 1.]]
    )
    P, Q, L, U = plu_decomposition_in_place(D)
    assert np.allclose(P @ D @ Q, L @ U)
    

def test_rank_one_matrices():
    A = np.array(
        [[0.,0.,1.],
        [0., 0, 0],
        [0, 0, 0]]
    )
    P, Q, L, U = plu_decomposition_in_place(A)
    r1 = U.shape[0]
    r2 = L.shape[1]
    assert r1 == 1
    assert r2 == 1 
    assert np.allclose(P @ A @ Q, L @ U)

    B = np.array(
        [[0.,0.,0.],
        [0., 1., 0],
        [0, 0, 0]]
    )
    P, Q, L, U = plu_decomposition_in_place(B)
    r1 = U.shape[0]
    r2 = L.shape[1]
    assert r1 == 1
    assert r2 == 1 
    assert np.allclose(P @ B @ Q, L @ U)


