using TestItemRunner

# Only run items from this package's test/ directory (not e.g. a depot inside the repo).
@run_package_tests filter = ti -> startswith(ti.filename, @__DIR__)
