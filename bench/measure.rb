#!/usr/bin/env ruby
# Standard library only; Python stays in tools/reference.py as the test oracle.
require 'json'
require 'open3'
require 'digest'
require 'time'

def capture(*command)
  stdout, stderr, status = Open3.capture3(*command)
  raise "#{command.first} failed: #{stderr}" unless status.success?
  stdout.strip
end

def median(values)
  sorted = values.sort
  middle = sorted.length / 2
  sorted.length.odd? ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2.0
end

output = ARGV.fetch(0)
engine = File.expand_path('build/release/llm')
model = File.expand_path('models/gpt2')
prompt = 'The capital of France is'
command = [engine, 'bench', '--model', model, '--prompt', prompt,
           '--max-new-tokens', '8', '--repeat', '3', '--warmup', '1']
raw = JSON.parse(capture(*command))
samples = raw.fetch('samples')
raise 'nondeterministic benchmark' unless samples.map { |s| s.fetch('generated_ids') }.uniq.length == 1
raise 'incomplete benchmark' unless samples.all? { |s| s.fetch('generated_ids').length == 8 }
File.write(File.join(output, 'cpu.json'), JSON.pretty_generate(raw) + "\n")
manifest = JSON.parse(File.read('tools/gpt2-manifest.json'))
config = JSON.parse(File.read(File.join(model, 'config.json')))
header_bytes = 0
header = File.open(File.join(model, 'model.safetensors'), 'rb') do |file|
  header_bytes = file.read(8).unpack1('Q<')
  JSON.parse(file.read(header_bytes))
end
parameters = header.reject { |name, _| name == '__metadata__' || name.end_with?('.attn.bias', '.attn.masked_bias') }
paths = Dir['src/**/*', 'include/**/*', 'tests/**/*', 'tools/**/*', 'bench/*', 'CMake*', '.github/workflows/*']
             .select { |path| File.file?(path) && !path.include?('__pycache__') && !path.include?('.bootstrap') }.sort
source_hashes = paths.to_h { |path| [path, Digest::SHA256.file(path).hexdigest] }
throughputs = samples.map { |s| s.fetch('tokens_per_second') }
decode = samples.map { |s| (s.fetch('generated_ids').length - 1) * 1000.0 / s.fetch('decode_ms') }
hardware = JSON.parse(capture('system_profiler', 'SPHardwareDataType', '-json')).fetch('SPHardwareDataType').first
report = {
  recorded_at_utc: Time.now.utc.iso8601,
  # Select only public hardware fields; never persist serial numbers or UUIDs.
  hardware: {chip: hardware.fetch('chip_type'), model: hardware.fetch('machine_model'),
             machine: hardware.fetch('machine_name'), memory: hardware.fetch('physical_memory'),
             cpu_topology: hardware.fetch('number_processors'),
             os: capture('sw_vers'), architecture: capture('uname', '-m')},
  toolchain: {clang: capture('clang++', '--version'), cmake: capture('cmake', '--version'),
              xcode: capture('xcodebuild', '-version'), ruby: RUBY_DESCRIPTION,
              python: capture('.venv/bin/python', '--version'),
              build: 'Release, C++20, compiler default -O3 -DNDEBUG, -ffp-contract=off; no fast-math'},
  git_parent: capture('git', 'rev-parse', 'HEAD'),
  git_status_at_measurement: capture('git', 'status', '--short'),
  source_sha256: source_hashes,
  engine_binary_sha256: Digest::SHA256.file(engine).hexdigest,
  model: manifest, model_config: config,
  parameter_count: parameters.values.sum { |tensor| tensor.fetch('shape').inject(1, :*) },
  weight_file_bytes: File.size(File.join(model, 'model.safetensors')),
  loader_regression: {payload_offset_bytes: 8 + header_bytes,
                       aligned_for_float_pointer: (8 + header_bytes) % 4 == 0,
                       mapped_byte_view_load_succeeded: true},
  quantization: {scheme: 'none', group_size: nil, per_tensor_precision: 'all F32'},
  reduction_precision: 'F64',
  backend: 'naive_cpu', engine_threads: 1, kv_cache: false,
  prompt: prompt, prompt_ids: raw.fetch('prompt_ids'), prompt_tokens: raw.fetch('prompt_ids').length,
  generated_tokens: 8, context_capacity: raw.fetch('context_capacity'), sampling: 'greedy, fixed length; EOS ignored for bench',
  warmups: 1, warmup_policy: 'one prompt forward before measured samples', repeats: 3,
  thermal_soak: false, power_and_temperature: 'not controlled or measured',
  timing_scope: 'model load/tokenization excluded; each output token recomputes the full prefix; no KV cache',
  command: command, reference_report: 'reference.json', raw_cpu_report: 'cpu.json',
  summary: {median_tokens_per_second: median(throughputs),
            min_tokens_per_second: throughputs.min, max_tokens_per_second: throughputs.max,
            median_first_token_ms: median(samples.map { |s| s.fetch('first_token_ms') }),
            median_decode_tokens_per_second: median(decode), peak_rss_bytes: raw.fetch('peak_rss_bytes')}
}
File.write(File.join(output, 'metadata.json'), JSON.pretty_generate(report) + "\n")
puts JSON.pretty_generate(report.fetch(:summary))
