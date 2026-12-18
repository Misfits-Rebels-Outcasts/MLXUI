// MLXUI: stand-in for the slice of <Python.h> and nanobind that the vendored SpatialKit sources use, so they compile
// unchanged without Python. Arrays are plain C-contiguous buffers; dicts and lists hold the stats the entry points
// return. spatialkit_c.cpp builds the inputs and reads the results. Not part of upstream mlx-spatial.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nanobind {

class object;
class dict;
class list;

namespace detail {

struct Array {
  std::string dtype;
  std::vector<long> shape;  // Py_ssize_t
  std::vector<long> strides;  // bytes, C-contiguous; filled by PyObject_GetBuffer
  void *data = nullptr;
  std::size_t itemsize = 0;
  std::shared_ptr<void> owner;
};

struct Node {
  enum class Kind { none, array, integer, real, boolean, string, tuple, list, dict } kind = Kind::none;
  Array array;
  int64_t integer = 0;
  double real = 0;
  bool boolean = false;
  std::string string;
  std::vector<object> items;
  std::shared_ptr<std::map<std::string, object>> entries;
};

template <typename T> constexpr const char *dtype_of() {
  if constexpr (std::is_same_v<T, float>) return "float32";
  else if constexpr (std::is_same_v<T, double>) return "float64";
  else if constexpr (std::is_same_v<T, int64_t>) return "int64";
  else if constexpr (std::is_same_v<T, int32_t>) return "int32";
  else if constexpr (std::is_same_v<T, uint8_t>) return "uint8";
  else static_assert(sizeof(T) == 0, "unsupported dtype");
}

/// The one None, so upstream's `object.ptr() != Py_None` works (defined after `object`).
Node *none_node();

}  // namespace detail

class object {
 public:
  object() : node_(std::make_shared<detail::Node>()) {}
  template <typename T, std::enable_if_t<std::is_same_v<T, bool>, int> = 0>
  object(T value) : object() { node_->kind = detail::Node::Kind::boolean; node_->boolean = value; }
  template <typename T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> = 0>
  object(T value) : object() { node_->kind = detail::Node::Kind::integer; node_->integer = static_cast<int64_t>(value); }
  template <typename T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
  object(T value) : object() { node_->kind = detail::Node::Kind::real; node_->real = static_cast<double>(value); }
  object(const char *value) : object() { node_->kind = detail::Node::Kind::string; node_->string = value; }
  object(std::string value) : object() { node_->kind = detail::Node::Kind::string; node_->string = std::move(value); }

  static object array(detail::Array array) {
    object result;
    result.node_->kind = detail::Node::Kind::array;
    result.node_->array = std::move(array);
    return result;
  }

  static object none() {
    object result;
    result.node_ = std::shared_ptr<detail::Node>(detail::none_node(), [](detail::Node *) {});
    return result;
  }
  bool is_none() const { return node_->kind == detail::Node::Kind::none; }

  detail::Node *ptr() const { return node_.get(); }
  const detail::Node &node() const { return *node_; }

 protected:
  std::shared_ptr<detail::Node> node_;
};

namespace detail {
inline Node *none_node() {
  static Node none;
  return &none;
}
}  // namespace detail

class dict : public object {
 public:
  dict() {
    node_->kind = detail::Node::Kind::dict;
    node_->entries = std::make_shared<std::map<std::string, object>>();
  }
  object &operator[](const char *key) { return (*node_->entries)[key]; }
  object &operator[](const std::string &key) { return (*node_->entries)[key]; }
  const std::map<std::string, object> &entries() const { return *node_->entries; }
};

class list : public object {
 public:
  list() { node_->kind = detail::Node::Kind::list; }
  void append(object value) { node_->items.push_back(std::move(value)); }
};

class tuple : public object {
 public:
  tuple() { node_->kind = detail::Node::Kind::tuple; }
  std::size_t size() const { return node_->items.size(); }
  object operator[](std::size_t index) const { return node_->items.at(index); }
  void push_back(object value) { node_->items.push_back(std::move(value)); }
};

struct value_error : std::invalid_argument {
  explicit value_error(const char *message) : std::invalid_argument(message) {}
};
struct type_error : std::invalid_argument {
  explicit type_error(const char *message) : std::invalid_argument(message) {}
};

struct gil_scoped_release { gil_scoped_release() {} };
struct gil_scoped_acquire { gil_scoped_acquire() {} };

struct numpy {};

class capsule {
 public:
  capsule(void *pointer, void (*deleter)(void *) noexcept) : owner_(pointer, deleter) {}
  std::shared_ptr<void> owner() const { return owner_; }

 private:
  std::shared_ptr<void> owner_;
};

template <typename Framework, typename T>
class ndarray {
 public:
  ndarray(T *data, std::initializer_list<std::size_t> shape, const capsule &owner) {
    array_.dtype = detail::dtype_of<T>();
    for (std::size_t dim : shape) array_.shape.push_back(static_cast<long>(dim));
    array_.data = data;
    array_.itemsize = sizeof(T);
    array_.owner = owner.owner();
  }
  object cast() const { return object::array(array_); }

 private:
  detail::Array array_;
};

inline object getattr(const object &value, const char *name) {
  const auto &array = value.node().array;
  const std::string key = name;
  if (key == "dtype") return object(array.dtype);
  if (key == "ndim") return object(static_cast<int64_t>(array.shape.size()));
  if (key == "shape") {
    tuple shape;
    for (long dim : array.shape) shape.push_back(object(static_cast<int64_t>(dim)));
    return shape;
  }
  throw type_error("nb_shim: unsupported attribute");
}

inline object str(const object &value) { return value; }

template <typename... Args> tuple make_tuple(Args &&...values) {
  tuple result;
  (result.push_back(object(std::forward<Args>(values))), ...);
  return result;
}

/// A byte string, held as a rank-1 uint8 array the C bridge copies out.
class bytes : public object {
 public:
  bytes(const char *data, std::size_t size) {
    auto owned = std::make_shared<std::vector<uint8_t>>(data, data + size);
    detail::Array array;
    array.dtype = "uint8";
    array.shape = {static_cast<long>(size)};
    array.data = owned->data();
    array.itemsize = 1;
    array.owner = owned;
    node_->kind = detail::Node::Kind::array;
    node_->array = std::move(array);
  }
};

template <typename T> T cast(const object &value);
template <> inline std::string cast<std::string>(const object &value) { return value.node().string; }
template <> inline int64_t cast<int64_t>(const object &value) { return value.node().integer; }
template <> inline double cast<double>(const object &value) {
  return value.node().kind == detail::Node::Kind::integer ? static_cast<double>(value.node().integer) : value.node().real;
}
template <> inline tuple cast<tuple>(const object &value) {
  tuple result;
  for (const auto &item : value.node().items) result.push_back(item);
  return result;
}

}  // namespace nanobind

// The buffer-protocol subset `mesh_common::BufferView` uses: contiguous arrays only.
using PyObject = nanobind::detail::Node;
#define Py_None (nanobind::detail::none_node())
using Py_ssize_t = long;
struct Py_buffer {
  void *buf = nullptr;
  Py_ssize_t itemsize = 0;
  int ndim = 0;
  const Py_ssize_t *shape = nullptr;
  const Py_ssize_t *strides = nullptr;
};
constexpr int PyBUF_STRIDES = 0x0018;
constexpr int PyBUF_FORMAT = 0x0004;

inline int PyObject_GetBuffer(PyObject *object, Py_buffer *view, int) {
  if (object == nullptr || object->kind != nanobind::detail::Node::Kind::array) return -1;
  view->buf = object->array.data;
  view->itemsize = static_cast<Py_ssize_t>(object->array.itemsize);
  view->ndim = static_cast<int>(object->array.shape.size());
  view->shape = object->array.shape.data();
  // Upstream's read_matrix_value falls back to a row stride of 0 for a rank-1 buffer without strides, so report them.
  auto &array = object->array;
  array.strides.assign(array.shape.size(), static_cast<long>(array.itemsize));
  for (std::size_t axis = array.shape.size(); axis-- > 1;) array.strides[axis - 1] = array.strides[axis] * array.shape[axis];
  view->strides = array.strides.data();
  return 0;
}
inline void PyBuffer_Release(Py_buffer *) {}
inline void PyErr_Clear() {}
inline int PyObject_HasAttrString(PyObject *object, const char *) {
  return object != nullptr && object->kind == nanobind::detail::Node::Kind::array;
}
