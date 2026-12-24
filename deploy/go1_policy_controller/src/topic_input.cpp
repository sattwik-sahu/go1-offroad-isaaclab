// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#include "go1_policy_controller/topic_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "rclcpp/serialization.hpp"
#include "rclcpp/typesupport_helpers.hpp"
#include "rosidl_typesupport_introspection_cpp/field_types.hpp"
#include "rosidl_typesupport_introspection_cpp/message_introspection.hpp"

namespace go1_policy_controller
{
namespace
{
namespace ri = rosidl_typesupport_introspection_cpp;
using Members = ri::MessageMembers;

/// One step of a path such as "pose.position.x" or "position[3]".
struct Step {const ri::MessageMember * member; int index;};
using Path = std::vector<Step>;

bool is_number(uint8_t type)
{
  return type != ri::ROS_TYPE_STRING && type != ri::ROS_TYPE_WSTRING && type != ri::ROS_TYPE_MESSAGE &&
         type != ri::ROS_TYPE_WCHAR && type != ri::ROS_TYPE_LONG_DOUBLE;
}

Path parse(const Members * members, const std::string & text, const std::string & type)
{
  Path path;
  std::stringstream stream(text);
  for (std::string part; std::getline(stream, part, '.'); ) {
    int index = -1;
    if (const auto open = part.find('['); open != std::string::npos) {
      index = std::stoi(part.substr(open + 1));
      part.resize(open);
    }
    const auto * begin = members ? members->members_ : nullptr;
    const auto * end = members ? begin + members->member_count_ : nullptr;
    const auto * m = std::find_if(begin, end, [&](const auto & c) {return part == c.name_;});
    if (m == end) {
      std::string names;
      for (const auto * c = begin; c != end; ++c) {names += std::string(names.empty() ? "" : ", ") + c->name_;}
      throw std::runtime_error(type + " has no field '" + text + "'. At '" + part + "' there is: " + names);
    }
    path.push_back({m, index});
    members = m->type_id_ == ri::ROS_TYPE_MESSAGE ? static_cast<const Members *>(m->members_->data) : nullptr;
  }
  if (path.empty() || !is_number(path.back().member->type_id_)) {
    throw std::runtime_error("'" + text + "' in " + type + " is not a number or a list of numbers");
  }
  return path;
}

double number(const void * p, uint8_t type)
{
  const auto as = [p](auto zero) {return static_cast<double>(*static_cast<const decltype(zero) *>(p));};
  switch (type) {
    case ri::ROS_TYPE_FLOAT: return as(float{});
    case ri::ROS_TYPE_DOUBLE: return as(double{});
    case ri::ROS_TYPE_INT8: return as(int8_t{});
    case ri::ROS_TYPE_INT16: return as(int16_t{});
    case ri::ROS_TYPE_INT32: return as(int32_t{});
    case ri::ROS_TYPE_INT64: return as(int64_t{});
    case ri::ROS_TYPE_UINT16: return as(uint16_t{});
    case ri::ROS_TYPE_UINT32: return as(uint32_t{});
    case ri::ROS_TYPE_UINT64: return as(uint64_t{});
    case ri::ROS_TYPE_BOOLEAN: return as(bool{});
    default: return as(uint8_t{});  // uint8, char, octet
  }
}

void extract(const void * message, const Step * step, const Step * end, std::vector<double> & out)
{
  const auto & m = *step->member;
  const void * field = static_cast<const uint8_t *>(message) + m.offset_;
  const auto visit = [&](const void * item) {
      if (step + 1 == end) {out.push_back(number(item, m.type_id_));} else {extract(item, step + 1, end, out);}
    };
  if (!m.is_array_) {return visit(field);}
  const size_t n = m.size_function ? m.size_function(field) : m.array_size_;
  for (size_t i = 0; i < n; ++i) {
    if (step->index >= 0 && i != static_cast<size_t>(step->index)) {continue;}
    if (m.type_id_ == ri::ROS_TYPE_BOOLEAN) {  // vector<bool> has no addressable items
      bool value = false;
      m.fetch_function(field, i, &value);
      out.push_back(value);
    } else {
      visit(m.get_const_function(field, i));
    }
  }
}

/// A message whose type is only known at run time.
class AnyMessage
{
public:
  explicit AnyMessage(const std::string & type)
  : type_(type), library_(rclcpp::get_typesupport_library(type, "rosidl_typesupport_cpp")),
    introspection_(rclcpp::get_typesupport_library(type, "rosidl_typesupport_introspection_cpp")),
    serialization_(rclcpp::get_message_typesupport_handle(type, "rosidl_typesupport_cpp", *library_)),
    members_(static_cast<const Members *>(
        rclcpp::get_message_typesupport_handle(type, "rosidl_typesupport_introspection_cpp", *introspection_)->data)),
    memory_(members_->size_of_ / sizeof(std::max_align_t) + 1)
  {
    members_->init_function(memory_.data(), rosidl_runtime_cpp::MessageInitialization::ZERO);
  }
  ~AnyMessage() {members_->fini_function(memory_.data());}
  AnyMessage(const AnyMessage &) = delete;
  AnyMessage & operator=(const AnyMessage &) = delete;

  void add(const std::string & field) {paths_.push_back(parse(members_, field, type_));}
  std::vector<double> read(const rclcpp::SerializedMessage & raw)
  {
    serialization_.deserialize_message(&raw, memory_.data());
    std::vector<double> out;
    for (const auto & path : paths_) {extract(memory_.data(), path.data(), path.data() + path.size(), out);}
    return out;
  }

private:
  std::string type_;
  std::shared_ptr<rcpputils::SharedLibrary> library_, introspection_;
  rclcpp::SerializationBase serialization_;
  const Members * members_;
  std::vector<std::max_align_t> memory_;
  std::vector<Path> paths_;
};

/// Best effort connects to every publisher. Reliable sends lost pieces again, which large images need, but it only
/// connects to publishers that are reliable too. Only the newest message matters.
rclcpp::QoS qos(bool reliable) {return reliable ? rclcpp::QoS(1).reliable() : rclcpp::QoS(1).best_effort();}
}  // namespace

TopicInput::TopicInput(
  rclcpp_lifecycle::LifecycleNode & node, const std::string & topic, const std::string & type,
  const std::vector<std::string> & fields, size_t size, bool reliable)
: buffer_(std::make_shared<Buffer>(node.get_logger(), topic, size))
{
  auto message = std::make_shared<AnyMessage>(type);
  for (const auto & field : fields) {message->add(field);}
  subscription_ = node.create_generic_subscription(
    topic, type, qos(reliable), [buffer = buffer_, message](std::shared_ptr<const rclcpp::SerializedMessage> raw) {
      buffer->store(message->read(*raw));
    });
}

TopicInput::TopicInput(
  rclcpp_lifecycle::LifecycleNode & node, const std::string & topic, const ImageOptions & image, size_t size,
  bool reliable)
: buffer_(std::make_shared<Buffer>(node.get_logger(), topic, size))
{
  subscription_ = node.create_subscription<sensor_msgs::msg::Image>(
    topic, qos(reliable), [buffer = buffer_, image](const sensor_msgs::msg::Image & msg) {
      std::vector<double> values;
      try {
        image.convert(msg, values);
      } catch (const std::exception & e) {
        RCLCPP_WARN_THROTTLE(
          buffer->logger, buffer->steady, 2000, "Ignoring image on %s: %s", buffer->topic.c_str(), e.what());
        return;
      }
      buffer->store(std::move(values));
    });
}

void TopicInput::Buffer::store(std::vector<double> && v)
{
  if (v.size() != size || !std::all_of(v.begin(), v.end(), [](double x) {return std::isfinite(x);})) {
    RCLCPP_WARN_THROTTLE(
      logger, steady, 2000, "Ignoring message on %s: it has %zu values, the policy expects %zu finite ones",
      topic.c_str(), v.size(), size);
    return;
  }
  const std::lock_guard<std::mutex> lock(mutex);
  values.swap(v);
  const auto now = steady.now();
  longest_gap = std::max(longest_gap, (now - std::max(stamp, begin)).seconds());
  ++count;
  stamp = now;
}

void TopicInput::restart_statistics()
{
  const std::lock_guard<std::mutex> lock(buffer_->mutex);
  buffer_->begin = buffer_->steady.now();
  buffer_->count = 0;
  buffer_->longest_gap = 0.0;
}

std::string TopicInput::statistics()
{
  const std::lock_guard<std::mutex> lock(buffer_->mutex);
  const auto now = buffer_->steady.now();
  const double gap = std::max(buffer_->longest_gap, (now - std::max(buffer_->stamp, buffer_->begin)).seconds());
  char text[100];
  std::snprintf(
    text, sizeof(text), "%.1f per second, longest gap %.2f s",
    static_cast<double>(buffer_->count) / std::max(1e-3, (now - buffer_->begin).seconds()), gap);
  return text;
}

void TopicInput::read(std::vector<double> & out, rclcpp::Time & stamp)
{
  const std::lock_guard<std::mutex> lock(buffer_->mutex);
  if (buffer_->values.empty()) {return;}
  std::copy(buffer_->values.begin(), buffer_->values.end(), out.begin());
  stamp = buffer_->stamp;
}

ImageOptions::ImageOptions(const YAML::Node & node)
{
  for (const auto & entry : node) {
    const auto key = entry.first.as<std::string>();
    const auto & v = entry.second;
    const auto choose = [&](const std::string & yes, const std::string & no) {
        const auto text = v.as<std::string>();
        if (text != yes && text != no) {throw std::runtime_error("image." + key + " must be " + yes + " or " + no);}
        return text == yes;
      };
    if (key == "crop") {
      crop = v.as<std::vector<int>>();
    } else if (key == "resize") {
      const auto size = v.as<std::vector<int>>();
      if (size.size() != 2 || size[0] < 1 || size[1] < 1) {throw std::runtime_error("image.resize is [height, width]");}
      height = size[0];
      width = size[1];
    } else if (key == "interpolation") {
      bilinear = choose("bilinear", "nearest");
    } else if (key == "layout") {
      channels_first = choose("chw", "hwc");
    } else if (key == "color") {
      bgr = choose("bgr", "rgb");
    } else if (key == "invalid") {
      invalid = v.as<double>();
    } else {
      throw std::runtime_error("unknown setting image." + key);
    }
  }
  if (crop.size() != 4 || *std::min_element(crop.begin(), crop.end()) < 0) {
    throw std::runtime_error("image.crop is [top, bottom, left, right] in pixels");
  }
}

void ImageOptions::convert(const sensor_msgs::msg::Image & image, std::vector<double> & out) const
{
  size_t in_channels = 1, bytes = 1;
  bool swap = false, depth = false;
  const auto & e = image.encoding;
  if (e == "rgb8" || e == "bgr8" || e == "rgba8" || e == "bgra8") {
    in_channels = e.size() == 5 ? 4 : 3;
    swap = (e[0] == 'b') != bgr;
  } else if (e == "16UC1" || e == "mono16") {
    bytes = 2;
    depth = e == "16UC1";
  } else if (e == "32FC1") {
    bytes = 4;
    depth = true;
  } else if (e != "mono8" && e != "8UC1") {
    throw std::runtime_error("encoding " + e + " is not supported");
  }
  const size_t used = std::min<size_t>(in_channels, 3);
  if (used != channels) {
    throw std::runtime_error(
            "it has " + std::to_string(used) + " channel(s), the policy expects " + std::to_string(channels));
  }
  const int rows = static_cast<int>(image.height) - crop[0] - crop[1];
  const int cols = static_cast<int>(image.width) - crop[2] - crop[3];
  if (rows < 1 || cols < 1) {throw std::runtime_error("crop is larger than the image");}
  if (image.is_bigendian && bytes > 1) {throw std::runtime_error("big-endian images are not supported");}
  if (image.step < image.width * in_channels * bytes || image.data.size() < size_t{image.step} * image.height) {
    throw std::runtime_error("the data is shorter than its size says");
  }
  const int h = height ? height : rows, w = width ? width : cols;

  const auto pixel = [&](int r, int c, size_t ch) {
      r = std::clamp(r, 0, rows - 1) + crop[0];
      c = std::clamp(c, 0, cols - 1) + crop[2];
      const uint8_t * p = image.data.data() + size_t{image.step} * r + (c * in_channels + ch) * bytes;
      double v = *p;
      if (bytes == 2) {uint16_t x; std::memcpy(&x, p, 2); v = x;}
      if (bytes == 4) {float x; std::memcpy(&x, p, 4); v = static_cast<double>(x);}
      return !std::isfinite(v) || (depth && v == 0.0) ? invalid : v;
    };
  out.resize(static_cast<size_t>(h) * w * channels);
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      // Pixel centres line up, as in OpenCV and torch (align_corners=False).
      const double y = (r + 0.5) * rows / h - 0.5, x = (c + 0.5) * cols / w - 0.5;
      for (size_t ch = 0; ch < channels; ++ch) {
        const size_t source = swap ? 2 - ch : ch;
        double v;
        if (bilinear) {
          const int y0 = static_cast<int>(std::floor(y)), x0 = static_cast<int>(std::floor(x));
          const double fy = y - y0, fx = x - x0;
          v = (1 - fy) * ((1 - fx) * pixel(y0, x0, source) + fx * pixel(y0, x0 + 1, source)) +
            fy * ((1 - fx) * pixel(y0 + 1, x0, source) + fx * pixel(y0 + 1, x0 + 1, source));
        } else {
          v = pixel(static_cast<int>(std::floor(y + 0.5)), static_cast<int>(std::floor(x + 0.5)), source);
        }
        out[channels_first ? (ch * h + r) * w + c : (static_cast<size_t>(r) * w + c) * channels + ch] = v;
      }
    }
  }
}

}  // namespace go1_policy_controller
