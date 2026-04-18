import unittest
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import _broadcast_shape, _align_left


class TestBroadcastShape(unittest.TestCase):
    def test_align_left(self):
        self.assertEqual(_align_left((2, 3, 4), (4,)), ((2, 3, 4), (1, 1, 4)))
        self.assertEqual(_align_left((3, 1), (2, 3, 4)), ((1, 3, 1), (2, 3, 4)))
        self.assertEqual(_align_left((5,), (5,)), ((5,), (5,)))
        self.assertEqual(_align_left((), (2, 3)), ((1, 1), (2, 3)))
        self.assertEqual(_align_left((4,), (2, 3, 4)), ((1, 1, 4), (2, 3, 4)))

    def test_broadcast_shape_same_shape(self):
        self.assertEqual(_broadcast_shape((2, 3), (2, 3)), (2, 3))
        self.assertEqual(_broadcast_shape((5,), (5,)), (5,))
        self.assertEqual(_broadcast_shape((), ()), ())

    def test_broadcast_shape_high_to_low(self):
        self.assertEqual(_broadcast_shape((2, 3, 4), (4,)), (2, 3, 4))
        self.assertEqual(_broadcast_shape((2, 3, 4, 5), (5,)), (2, 3, 4, 5))
        self.assertEqual(_broadcast_shape((3, 4), (4,)), (3, 4))

    def test_broadcast_shape_low_to_high(self):
        self.assertEqual(_broadcast_shape((4,), (2, 3, 4)), (2, 3, 4))
        self.assertEqual(_broadcast_shape((5,), (2, 3, 4, 5)), (2, 3, 4, 5))

    def test_broadcast_shape_middle_dim(self):
        self.assertEqual(_broadcast_shape((2, 3, 4), (3, 1)), (2, 3, 4))
        self.assertEqual(_broadcast_shape((2, 3, 4), (2, 1, 4)), (2, 3, 4))
        self.assertEqual(_broadcast_shape((5, 1, 3), (1, 4, 1)), (5, 4, 3))

    def test_broadcast_shape_scalar(self):
        self.assertEqual(_broadcast_shape((2, 3), ()), (2, 3))
        self.assertEqual(_broadcast_shape((), (5,)), (5,))
        self.assertEqual(_broadcast_shape((), ()), ())


class TestBroadcasting(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def generate_test_data(self, shape1, shape2):
        np_data1 = np.random.uniform(-10, 10, size=shape1).astype(np.float32)
        np_data2 = np.random.uniform(-10, 10, size=shape2).astype(np.float32)
        t1 = Tensor(np_data1)
        t2 = Tensor(np_data2)
        return np_data1, np_data2, t1, t2

    def test_same_shape_add(self):
        shape = (2, 3)
        np1, np2, t1, t2 = self.generate_test_data(shape, shape)
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_high_dim_to_low_dim_add(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_low_dim_to_high_dim_add(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_low, shape_high)
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_middle_dim_broadcast_add(self):
        shape1 = (2, 3, 4)
        shape2 = (3, 1)
        np1, np2, t1, t2 = self.generate_test_data(shape1, shape2)
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_middle_dim_broadcast_reverse(self):
        shape1 = (3, 1)
        shape2 = (2, 3, 4)
        np1, np2, t1, t2 = self.generate_test_data(shape1, shape2)
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_broadcast_add(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 5.0
        t = Tensor(np_data)
        np_result = np_data + scalar
        t_result = (t + scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_broadcast_reverse_add(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 5.0
        t = Tensor(np_data)
        np_result = scalar + np_data
        t_result = (scalar + t).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_multiple_operations(self):
        shape1 = (2, 3, 4)
        shape2 = (3, 1)
        shape3 = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape1, shape2)
        np3 = np.random.uniform(-10, 10, size=shape3).astype(np.float32)
        t3 = Tensor(np3)
        
        np_result = np1 + np2 * np3
        t_result = (t1 + t2 * t3).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-5)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_with_leading_ones(self):
        shape1 = (1, 3, 4)
        shape2 = (2, 1, 4)
        np1, np2, t1, t2 = self.generate_test_data(shape1, shape2)
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)
        self.assertEqual(t_result.shape, (2, 3, 4))


class TestBroadcastingOperations(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def generate_test_data(self, shape1, shape2):
        np_data1 = np.random.uniform(-5, 5, size=shape1).astype(np.float32)
        np_data2 = np.random.uniform(-5, 5, size=shape2).astype(np.float32)
        t1 = Tensor(np_data1)
        t2 = Tensor(np_data2)
        return np_data1, np_data2, t1, t2

    def test_broadcast_sub(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 - np2
        t_result = (t1 - t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_mul(self):
        shape_high = (2, 3, 4)
        shape_mid = (3, 1)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_mid)
        np_result = np1 * np2
        t_result = (t1 * t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-5)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_div(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1 = np.random.uniform(1, 10, size=shape_high).astype(np.float32)
        np2 = np.random.uniform(1, 10, size=shape_low).astype(np.float32)
        t1 = Tensor(np1)
        t2 = Tensor(np2)
        np_result = np1 / np2
        t_result = (t1 / t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-5)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_pow(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1 = np.random.uniform(0.1, 5, size=shape_high).astype(np.float32)
        np2 = np.random.uniform(0.5, 2, size=shape_low).astype(np.float32)
        t1 = Tensor(np1)
        t2 = Tensor(np2)
        np_result = np1 ** np2
        t_result = (t1 ** t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-4)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_maximum(self):
        shape_high = (2, 3, 4)
        shape_mid = (3, 1)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_mid)
        np_result = np.maximum(np1, np2)
        t_result = t1.maximum(t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_minimum(self):
        shape_high = (2, 3, 4)
        shape_mid = (3, 1)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_mid)
        np_result = np.minimum(np1, np2)
        t_result = t1.minimum(t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_comparison_lt(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 < np2
        t_result = (t1 < t2).numpy()
        np.testing.assert_equal(t_result, np_result)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_comparison_gt(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 > np2
        t_result = (t1 > t2).numpy()
        np.testing.assert_equal(t_result, np_result)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_comparison_le(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 <= np2
        t_result = (t1 <= t2).numpy()
        np.testing.assert_equal(t_result, np_result)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_comparison_ge(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 >= np2
        t_result = (t1 >= t2).numpy()
        np.testing.assert_equal(t_result, np_result)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_broadcast_comparison_ne(self):
        shape_high = (2, 3, 4)
        shape_low = (4,)
        np1, np2, t1, t2 = self.generate_test_data(shape_high, shape_low)
        np_result = np1 != np2
        t_result = (t1 != t2).numpy()
        np.testing.assert_equal(t_result, np_result)
        self.assertEqual(t_result.shape, np_result.shape)


class TestInvalidBroadcasting(unittest.TestCase):
    def test_incompatible_shapes(self):
        with self.assertRaises(ValueError):
            t1 = Tensor(np.random.rand(2, 3))
            t2 = Tensor(np.random.rand(2, 4))
            _ = (t1 + t2).numpy()

    def test_incompatible_middle_dim(self):
        with self.assertRaises(ValueError):
            t1 = Tensor(np.random.rand(2, 3, 4))
            t2 = Tensor(np.random.rand(2, 4, 4))
            _ = (t1 + t2).numpy()

    def test_incompatible_leading_dim(self):
        with self.assertRaises(ValueError):
            t1 = Tensor(np.random.rand(3, 4))
            t2 = Tensor(np.random.rand(2, 3, 5))
            _ = (t1 + t2).numpy()

    def test_broadcast_to_incompatible_shape(self):
        with self.assertRaises(ValueError):
            t = Tensor(np.random.rand(2, 3))
            _ = t._broadcast_to((2, 4)).numpy()

    def test_broadcast_to_fewer_dimensions(self):
        with self.assertRaises(ValueError):
            t = Tensor(np.random.rand(2, 3, 4))
            _ = t._broadcast_to((3, 4)).numpy()


class TestScalarBroadcasting(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_scalar_add_int(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 5
        t = Tensor(np_data)
        np_result = np_data + scalar
        t_result = (t + scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_add_float(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 5.5
        t = Tensor(np_data)
        np_result = np_data + scalar
        t_result = (t + scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_sub(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 3.0
        t = Tensor(np_data)
        np_result = np_data - scalar
        t_result = (t - scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_sub_reverse(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 3.0
        t = Tensor(np_data)
        np_result = scalar - np_data
        t_result = (scalar - t).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_mul(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 2.5
        t = Tensor(np_data)
        np_result = np_data * scalar
        t_result = (t * scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-5)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_div(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(1, 10, size=shape).astype(np.float32)
        scalar = 2.0
        t = Tensor(np_data)
        np_result = np_data / scalar
        t_result = (t / scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-5)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_div_reverse(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(1, 10, size=shape).astype(np.float32)
        scalar = 10.0
        t = Tensor(np_data)
        np_result = scalar / np_data
        t_result = (scalar / t).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-5)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_pow(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(0.1, 5, size=shape).astype(np.float32)
        scalar = 2.0
        t = Tensor(np_data)
        np_result = np_data ** scalar
        t_result = (t ** scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-4)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_pow_reverse(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(0.1, 3, size=shape).astype(np.float32)
        scalar = 2.0
        t = Tensor(np_data)
        np_result = scalar ** np_data
        t_result = (scalar ** t).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-4)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_maximum(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 0.0
        t = Tensor(np_data)
        np_result = np.maximum(np_data, scalar)
        t_result = t.maximum(scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_minimum(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 0.0
        t = Tensor(np_data)
        np_result = np.minimum(np_data, scalar)
        t_result = t.minimum(scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_scalar_comparison(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        scalar = 5.0
        t = Tensor(np_data)
        
        np_result_lt = np_data < scalar
        t_result_lt = (t < scalar).numpy()
        np.testing.assert_equal(t_result_lt, np_result_lt)
        
        np_result_gt = np_data > scalar
        t_result_gt = (t > scalar).numpy()
        np.testing.assert_equal(t_result_gt, np_result_gt)

    def test_0d_tensor_broadcast(self):
        shape = (2, 3, 4)
        np_data = np.random.uniform(-10, 10, size=shape).astype(np.float32)
        np_scalar = np.array(5.0, dtype=np.float32)
        t = Tensor(np_data)
        t_scalar = Tensor(np_scalar)
        
        np_result = np_data + np_scalar
        t_result = (t + t_scalar).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)


class TestBroadcastEdgeCases(unittest.TestCase):
    def test_empty_tensor_broadcast(self):
        t1 = Tensor(np.empty((0, 3), dtype=np.float32))
        t2 = Tensor(np.empty((3,), dtype=np.float32))
        result = (t1 + t2).numpy()
        self.assertEqual(result.shape, (0, 3))

    def test_single_element_broadcast(self):
        shape_high = (2, 3, 4)
        shape_single = (1, 1, 1)
        np1 = np.random.rand(*shape_high).astype(np.float32)
        np2 = np.random.rand(*shape_single).astype(np.float32)
        t1 = Tensor(np1)
        t2 = Tensor(np2)
        
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_all_ones_broadcast(self):
        shape1 = (1, 1, 1)
        shape2 = (1, 1)
        np1 = np.random.rand(*shape1).astype(np.float32)
        np2 = np.random.rand(*shape2).astype(np.float32)
        t1 = Tensor(np1)
        t2 = Tensor(np2)
        
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)

    def test_expand_method(self):
        t = Tensor([1, 2, 3])
        expanded = t.expand(2, 3)
        np_result = np.array([1, 2, 3])[np.newaxis, :].repeat(2, axis=0)
        np.testing.assert_equal(expanded.numpy(), np_result)
        self.assertEqual(expanded.shape, (2, 3))

    def test_expand_with_negative_one(self):
        t = Tensor(np.random.rand(1, 3).astype(np.float32))
        expanded = t.expand(4, -1)
        self.assertEqual(expanded.shape, (4, 3))
        np.testing.assert_allclose(expanded.numpy()[0], expanded.numpy()[1], atol=1e-6)

    def test_expand_with_negative_one_preserve_dim(self):
        t = Tensor(np.random.rand(2, 1, 3).astype(np.float32))
        expanded = t.expand(2, 4, -1)
        self.assertEqual(expanded.shape, (2, 4, 3))

    def test_broadcast_where(self):
        np.random.seed(42)
        condition = np.random.choice([True, False], size=(2, 3, 4))
        x_np = np.random.rand(2, 3, 4).astype(np.float32)
        y_np = np.random.rand(4).astype(np.float32)
        
        cond_t = Tensor(condition)
        x_t = Tensor(x_np)
        y_t = Tensor(y_np)
        
        np_result = np.where(condition, x_np, y_np)
        t_result = cond_t.where(x_t, y_t).numpy()
        
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertEqual(t_result.shape, np_result.shape)


class TestDtypePromotionBroadcasting(unittest.TestCase):
    def test_int_float_broadcast(self):
        np_int = np.array([1, 2, 3], dtype=np.int32)
        np_float = np.array([0.5], dtype=np.float32)
        
        t_int = Tensor(np_int)
        t_float = Tensor(np_float)
        
        np_result = np_int + np_float
        t_result = (t_int + t_float).numpy()
        
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)
        self.assertTrue(np.issubdtype(t_result.dtype, np.floating))

    def test_different_float_types(self):
        np1 = np.array([1.0], dtype=np.float32)
        np2 = np.array([2.0], dtype=np.float32)
        
        t1 = Tensor(np1)
        t2 = Tensor(np2)
        
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        
        np.testing.assert_allclose(t_result, np_result, atol=1e-6)

    def test_same_dtype_broadcast(self):
        np1 = np.array([1, 2, 3], dtype=np.int32)
        np2 = np.array([4], dtype=np.int32)
        
        t1 = Tensor(np1)
        t2 = Tensor(np2)
        
        np_result = np1 + np2
        t_result = (t1 + t2).numpy()
        
        np.testing.assert_equal(t_result, np_result)
        self.assertEqual(t_result.dtype, np_result.dtype)


if __name__ == '__main__':
    unittest.main()
