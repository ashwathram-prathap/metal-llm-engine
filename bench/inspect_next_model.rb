#!/usr/bin/env ruby
# Metadata-only preflight required by the milestone-2 plan. No Qwen3 weights or implementation.
require 'json'
require 'open3'
require 'digest'
require 'fileutils'
require 'time'
revision = 'b968826d9c46dd6066d109eabc6255188de91218'
directory = '.cache/qwen3-inspection'
FileUtils.mkdir_p(directory)
files = %w[config.json model.safetensors.index.json LICENSE]
files.each do |name|
  url = "https://huggingface.co/Qwen/Qwen3-8B/resolve/#{revision}/#{name}"
  _, error, status = Open3.capture3('curl', '--fail', '--location', '--silent', '--show-error', url, '-o', "#{directory}/#{name}")
  raise error unless status.success?
end
config = JSON.parse(File.read("#{directory}/config.json"))
index = JSON.parse(File.read("#{directory}/model.safetensors.index.json"))
license = File.read("#{directory}/LICENSE")
raise 'unexpected license' unless license.include?('Apache License') && license.include?('Version 2.0, January 2004')
names = index.fetch('weight_map').keys
report = {recorded_at_utc: Time.now.utc.iso8601, model: 'Qwen/Qwen3-8B', revision: revision,
  status: 'metadata inspected only; not implemented, downloaded as weights, or inference-tested',
  license: 'Apache-2.0', files_sha256: files.to_h { |name| [name, Digest::SHA256.file("#{directory}/#{name}").hexdigest] },
  config: config, weight_metadata: index.fetch('metadata'), shards: index.fetch('weight_map').values.uniq.sort,
  has_qk_norm: names.include?('model.layers.0.self_attn.q_norm.weight') && names.include?('model.layers.0.self_attn.k_norm.weight'),
  has_qkv_bias: names.any? { |name| name.match?(/self_attn\.[qkv]_proj\.bias/) },
  has_separate_lm_head: names.include?('lm_head.weight'),
  required_later_work: ['Qwen3 model type and Q/K RMSNorm', 'bias-free attention projections',
                        'untied vocabulary projection and checkpoint sharding', 'Qwen3 chat/non-thinking template validation',
                        'independent HF reference tests before claiming support']}
File.write(File.join(ARGV.fetch(0), 'next-model-inspection.json'), JSON.pretty_generate(report) + "\n")
