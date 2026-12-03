CXXFLAGS = -std=c++17 -O3 -march=native -pthread -Wall -Wextra

bench: lstm
	cd .. && python cpp/export.py && ./cpp/lstm cpp

lstm: lstm.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f lstm weights.bin data.bin
