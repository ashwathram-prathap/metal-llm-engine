# Convert checkout paths to repo-relative paths before persisting build/test logs.
$stdout.sync = true
root = File.expand_path('..', __dir__)
ARGF.each_line { |line| puts line.gsub(root + '/', '').gsub(root, '.').chomp }
