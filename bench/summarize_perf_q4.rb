#!/usr/bin/env ruby
require 'json'
require 'digest'

root = ARGV.fetch(0, 'bench/results/perf-q4')
def read(path)
  JSON.parse(File.read(path))
end
before = read(root + '/before/metadata.json')
after = read(root + '/after/metadata.json')
raise 'incomplete measurements' unless [before, after].all? { |m| m.fetch('status') == 'measured' }
raise 'hardware differs' unless before.fetch('hardware') == after.fetch('hardware')
raise 'baseline version differs' unless before.fetch('llama_version') == after.fetch('llama_version')
raise 'model revision/payload differs' unless before.fetch('models') == after.fetch('models')
observations = [before, after].flat_map do |m|
  [m.fetch('power'), m.fetch('final_power')] + m.fetch('benchmarks').flat_map { |b| [b.fetch('before_power'), b.fetch('after_power')] }
end
raise 'power changed' unless observations.map { |p| p.fetch('on_ac') }.uniq.size == 1
raise 'Low Power Mode enabled' unless observations.all? { |p| p.fetch('low_power_mode_off') }
rows = []
%w[small big].each do |label|
  %w[short long].each do |scenario|
    select = ->(m, implementation) { m.fetch('benchmarks').find { |r| r.fetch('label') == label && r.fetch('scenario') == scenario && r.fetch('implementation') == implementation } || raise('missing workload') }
    b, a, lb, la = select.call(before, 'engine'), select.call(after, 'engine'), select.call(before, 'llama.cpp'), select.call(after, 'llama.cpp')
    [[b,a], [lb,la]].each do |old, new|
      old_command = old.fetch('command').map { |arg| arg.sub(root + '/before/', 'EVIDENCE/') }
      new_command = new.fetch('command').map { |arg| arg.sub(root + '/after/', 'EVIDENCE/') }
      raise 'benchmark settings changed' unless old_command == new_command
    end
    bd, ad = read(root + '/before/' + b.fetch('file')), read(root + '/after/' + a.fetch('file'))
    raise 'prompt changed' unless bd.fetch('prompt_ids') == ad.fetch('prompt_ids')
    generated = (bd.fetch('samples') + ad.fetch('samples')).map { |s| s.fetch('generated_ids') }
    raise 'greedy output changed' unless generated.uniq.size == 1
    rows << {model: label, prompt_tokens: a.fetch('prompt_tokens'), output_tokens: a.fetch('output_tokens'),
      before_decode: b.fetch('median_decode_tokens_per_second'), after_decode: a.fetch('median_decode_tokens_per_second'),
      decode_speedup: a.fetch('median_decode_tokens_per_second') / b.fetch('median_decode_tokens_per_second'),
      before_total: b.fetch('median_total_tokens_per_second'), after_total: a.fetch('median_total_tokens_per_second'),
      before_first_token_ms: b.fetch('median_first_token_ms'), after_first_token_ms: a.fetch('median_first_token_ms'),
      llama_before_decode: lb.fetch('median_decode_tokens_per_second'), llama_after_decode: la.fetch('median_decode_tokens_per_second'),
      llama_after_total: la.fetch('median_total_tokens_per_second'),
      remaining_decode_gap: la.fetch('median_decode_tokens_per_second') / a.fetch('median_decode_tokens_per_second'),
      after_peak_physical_footprint_gib: a.fetch('peak_physical_footprint_bytes') / (2.0**30),
      greedy_ids_unchanged: true}
  end
end
summary = {hardware: after.fetch('hardware'), on_ac: observations.first.fetch('on_ac'), low_power_mode_off: true,
  requested_ac_validation_met: observations.all? { |p| p.fetch('on_ac') },
  all_four_decode_workloads_improved: rows.all? { |r| r[:decode_speedup] > 1 },
  model_payloads_unchanged: true, rows: rows,
  before_metadata_sha256: Digest::SHA256.file(root + '/before/metadata.json').hexdigest,
  after_metadata_sha256: Digest::SHA256.file(root + '/after/metadata.json').hexdigest}
File.write(root + '/summary.json', JSON.pretty_generate(summary) + "\n")
lines = ['| Model | Prompt/output | Before decode tok/s | After decode tok/s | Speedup | llama.cpp rerun decode tok/s | After total tok/s |',
  '|---|---:|---:|---:|---:|---:|---:|']
rows.each { |r| lines << format('| %s | %d/%d | %.3f | %.3f | %.3fx | %.3f | %.3f |', r[:model], r[:prompt_tokens], r[:output_tokens], r[:before_decode], r[:after_decode], r[:decode_speedup], r[:llama_after_decode], r[:after_total]) }
File.write(root + '/benchmark-table.md', lines.join("\n") + "\n")
puts JSON.pretty_generate(summary)
