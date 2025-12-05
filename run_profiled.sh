#!/bin/bash
# Wrapper script to run the program multiple times for better gprof sampling

# Run the program 10 times to accumulate enough samples
for i in {1..10}; do
    echo "Run $i/10"
    ./bin/harknn > /dev/null 2>&1
done

echo "Profiling complete. Check gmon.out"

