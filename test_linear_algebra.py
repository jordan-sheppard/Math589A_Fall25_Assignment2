from general_linear_solver import forward_sub, backward_sub

import numpy as np 

def test_forward_sub_simple():
    L = np.array(
        [[1., 0., 0.],
        [2., 1., 0.],
        [3., 2., 1.]]
    )
    b1 = np.array([1.,1.,1])
    b2 = np.array([1.,1.,2])
    
    x1 = np.array([1., -1., 0.])
    x2 = np.array([1, -1., 1.])
    assert np.allclose(forward_sub(L, b1), x1)
    assert np.allclose(forward_sub(L, b2), x2)


def test_backward_sub_simple():
    U = np.array(
        [[1., 2., 3.],
        [0., 1., 2.],
        [0., 0., 1.]]
    )
    b1 = np.array([1.,2.,1])
    b2 = np.array([1.,2.,2]) 
    x1 = np.array([-2.,  0.,  1.])
    x2 = np.array([-1., -2.,  2.])

    assert np.allclose(backward_sub(U, b1), x1)
    assert np.allclose(backward_sub(U, b2), x2)

def test_backward_sub_inconsistent():
    U = np.array(
        [[1., 2., 3.],
        [0., 0., 1.],
        [0., 0., 5.]]
    )
    b = np.array([1., 2., 1.])  # Equations are inconsistent: x3=2, 5x3=1.

    assert backward_sub(U, b) is None

def test_backward_sub_zero_row_zero_entry():
    U = np.array(
        [[1., 2., 3.],
        [0., 1., 1.],
        [0., 0., 0.]]
    )
    b = np.array([1., 2., 0.])
    
    x = backward_sub(U, b)
    assert x is not None        # This system is consistent 
    assert np.allclose(x[:2], np.array([-3., 2.]))  # Ensure 1st 2 variables are consistent.

    U = np.array(
        [[1., 2., 3.],
        [0., 0., 0.],
        [0., 0., 1.]]
    )
    b = np.array([1., 0., 2.])

    x = backward_sub(U, b)
    assert x is not None        # This system is consistent 
    assert np.allclose(x[2], 2.)
    assert np.allclose(x[0], -5.)

