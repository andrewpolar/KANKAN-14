#pragma once
#include <vector>
#include <random>
#include <cassert>

void AssignMinAndDelta(double domainMin, double domainMax, int nPoints, double& xmin, double& deltax) {
	double gap = (domainMax - domainMin) * 0.05;
	xmin = (domainMin - gap);
	deltax = ((domainMax + gap) - xmin) / (nPoints - 1);
}

void MakeRandomLayer(std::vector<std::vector<double>>& matrix, double fmin, double fmax, std::mt19937& RND) {
	double mean = (fmax + fmin) / 2.0;
	double range = (fmax - fmin) / 4.0;
	double high = mean + range;
	double low = mean - range;
	std::uniform_real_distribution<double> dist(low, high);
	for (size_t i = 0; i < matrix.size(); ++i) {
		for (size_t j = 0; j < matrix[i].size(); ++j) {
			matrix[i][j] = dist(RND);
		}
	}
}

inline double Forward(double x, double xmin, double deltax,
	std::vector<std::vector<double>>& layer, std::vector<int>& indexes, std::vector<double>& offsets,
	int id) {
	double R = (x - xmin) / deltax;
	indexes[id] = (int)R;
	offsets[id] = R - indexes[id];
	assert(indexes[id] >= 0 && indexes[id] <= (int)layer[id].size() - 2);
	return layer[id][indexes[id]] + (layer[id][indexes[id] + 1] - layer[id][indexes[id]]) * offsets[id];
}

inline double Predict(double x, double xmin, double deltax, std::vector<std::vector<double>>& layer, int id) {
	double R = (x - xmin) / deltax;
	int index = (int)R;
	double offset = R - index;
	assert(index >= 0 && index <= (int)layer[id].size() - 2);
	return layer[id][index] + (layer[id][index + 1] - layer[id][index]) * offset;
}

inline double ComputeDerivative(const std::vector<std::vector<double>>& layer,
	const std::vector<int>& indexes, int id, double delta) {
	return (layer[id][indexes[id] + 1] - layer[id][indexes[id]]) / delta;
}

inline void Update(double delta, std::vector<std::vector<double>>& layer,
	const std::vector<int>& indexes, const std::vector<double>& offsets, int id) {
	double tmp = delta * offsets[id];
	layer[id][indexes[id] + 1] += tmp;
	layer[id][indexes[id]] += delta - tmp;
}

void NormalizeLayer(std::vector<std::vector<double>>& layer, int nBlocks, int nInputs,
	std::vector<double>& xmin, std::vector<double>& xmax, double targetMin, double targetMax) {
	for (int b = 0; b < nBlocks; ++b) {
		double ymin = xmin[b];
		double ymax = xmax[b];
		double s = (targetMax - targetMin) / (ymax - ymin);
		double shift = targetMin - s * ymin;
		double bias = shift;

		for (int j = 0; j < nInputs; ++j) {
			auto& f = layer[b * nInputs + j];
			for (size_t k = 0; k < f.size(); ++k)
				f[k] = s * f[k] + bias;
		}
		xmin[b] = targetMin;
		xmax[b] = targetMax;
	}
}