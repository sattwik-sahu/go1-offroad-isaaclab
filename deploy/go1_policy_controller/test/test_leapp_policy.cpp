// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
//
// Replays reference.csv, written by scripts/export_policy.py, and compares. Needs GO1_POLICY_BUNDLE=<...>.yaml.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "go1_policy_controller/leapp_policy.hpp"

using go1_policy_controller::LeappPolicy;
using go1_policy_controller::Tensor;

static Tensor * find(const std::vector<Tensor *> & list, const std::string & kind)
{
  for (auto * t : list) {if (t->kind == kind) {return t;}}
  return nullptr;
}

TEST(LeappPolicy, RejectsMissingFile) {EXPECT_ANY_THROW(LeappPolicy("/nonexistent.yaml"));}

TEST(LeappPolicy, ReproducesReference)
{
  const char * path = std::getenv("GO1_POLICY_BUNDLE");
  if (!path) {GTEST_SKIP() << "GO1_POLICY_BUNDLE is not set";}
  LeappPolicy policy(path);
  const auto * target = find(policy.external_outputs(), "target/joint/position");
  ASSERT_NE(target, nullptr);
  EXPECT_DOUBLE_EQ(policy.frequency(), 50.0);

  for (int run = 0; run < 2; ++run) {  // the second run proves that reset() clears the history
    policy.reset();
    std::ifstream file(std::filesystem::path(path).parent_path() / "reference.csv");
    ASSERT_TRUE(file.good());
    std::string line;
    int rows = 0;
    double worst = 0.0, total_ms = 0.0;
    while (std::getline(file, line)) {
      std::stringstream stream(line);
      std::vector<float> v;
      for (std::string cell; std::getline(stream, cell, ','); ) {v.push_back(std::stof(cell));}
      ASSERT_EQ(v.size(), 3u + 4u + 3u + 12u + 12u + 12u);
      auto it = v.begin();
      for (const auto * kind : {"state/body/angular_velocity", "state/body/rotation", "command/body/velocity",
          "state/joint/position", "state/joint/velocity"})
      {
        auto * t = find(policy.external_inputs(), kind);
        ASSERT_NE(t, nullptr) << kind;
        for (size_t k = 0; k < t->size(); ++k) {t->set(k, *it++);}
      }
      const auto begin = std::chrono::steady_clock::now();
      policy.step();
      total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
      for (int i = 0; i < 12; ++i) {
        worst = std::max(worst, static_cast<double>(std::abs(target->get(i) - *(it + i))));
      }
      ++rows;
    }
    EXPECT_GE(rows, 100);
    EXPECT_LT(worst, 1e-3);
    std::cout << rows << " steps, largest difference " << worst << " rad, " << total_ms / rows << " ms per step\n";
  }
}
