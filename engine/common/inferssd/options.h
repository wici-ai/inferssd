// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <vector>
struct common_params;

inline constexpr char common_ssd_no_experts_option[] = "--no-ssd-experts";

std::string common_ssd_option_name(const char * key);
void common_ssd_enable_auto_host_limit(common_params & params);
void common_ssd_prepare(common_params & params);
void common_ssd_print_schema();
bool common_ssd_print_projector_bytes(const char * path);
// Prints the facts of the model PATH with its extra SHARDS (--shard/--ple, an MTP head's file) as JSON, loaded to draft
// with its MTP head when MTP (llama_ssd_model_facts); false after printing why it failed.
bool common_ssd_print_model_facts(const std::string & path, const std::vector<std::string> & shards = {}, bool mtp = false,
        const std::string & projector = {});
