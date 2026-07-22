// ============================================================================
// KANKAN (Kolmogorov-Arnold Networks KAczmarz-Newton)
//
// Concept: Andrew Polar, Mike Poluektov
// Theory and algorithms are described in peer-reviewed publications.
// Additional information, examples and documentation are available at
// OpenKAN.org.
//
// KANKAN is a lightweight implementation of Kolmogorov-Arnold Networks using
// piecewise-linear Generalized Additive Models (GAMs).
//
// This project contains two complementary implementations:
//
//   • A procedural C implementation intended as a transparent reference.
//     It closely follows the underlying mathematics, is FPGA-friendly, and
//     is designed to be straightforward to translate into RTL or other
//     hardware-oriented implementations.
//
//   • An object-oriented C++ implementation centered around the KAN class.
//     It provides a compact and convenient API for CPU applications,
//     supports concurrent training by model averaging on disjoint datasets,
//     and can be easily wrapped for languages such as Python.
// 
// Code is Linux portable.
//
// Note:
// The acronym KANKAN has absolutely nothing to do with the famous dance.
// It stands for Kolmogorov-Arnold Networks KAczmarz-Newton.
//
// ---------------------------------------------------------------------------
// License
//
// If an end user somehow earns billions of US dollars using this software
// and later encounters the developer asking for spare change outside a
// McDonald's, the end user is under no obligation to buy the developer
// a sandwich.
//
// Symmetry Clause
//
// Likewise, if the developer becomes rich and famous by publishing this
// software and later meets an unfortunate end user who went bankrupt while
// using it, the developer is also under no obligation to buy the end user
// a sandwich.
//
// In short: use the software freely, and nobody owes anybody a sandwich.
// ============================================================================
// This first page contains several unit tests. Some are C, some C++. The C code 
// needs some understanding of mathematical core. It is only provided to those who
// wish to learn details and customize code for specific needs. For everybody else 
// there is class KAN. 

#include <iostream>
#include <chrono>
#include <thread>
#include <vector>
#include <random>
#include <cassert>
#include "Helper.h"
#include "Core.h"
#include "KAN.h"

//Prediction of determinants of random 4 * 4 matrices
//It is recommended to try same data on MATLAB, Keras, FastKAN and PyTorch
//this implementation is 10 to 100 times faster any of them.
void Determinants44() {
	//data parameters
	const int nTrainingRecords = 100'000;
	const int nValidationRecords = 20'000;
	const int nMatrixSize = 4;
	const int nFeatures = nMatrixSize * nMatrixSize;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double targetMin = -10'000.0;
	const double targetMax = 10'000.0;

	std::random_device rd;
	std::mt19937 rnd(rd());

	//data generation
	auto features_training = GenerateInput(nTrainingRecords, nFeatures, featureMin, featureMax, rnd);
	auto features_validation = GenerateInput(nValidationRecords, nFeatures, featureMin, featureMax, rnd);
	auto targets_training = ComputeDeterminantTarget(features_training, nMatrixSize);
	auto targets_validation = ComputeDeterminantTarget(features_validation, nMatrixSize);

	clock_t start_application = clock();
	clock_t current_time = clock();

	//training parameters
	const double termination = 0.97;
	const int nEpochs = 32;
	const double alpha = 0.2;

	//model
	const int nU0 = 70;
	const int nU1 = 1;
	const int nPoints0 = 4;
	const int nPoints1 = 16;
	//+ nFeatures
	std::vector<std::vector<double>> layer0(nU0 * nFeatures, std::vector<double>(nPoints0));
	std::vector<std::vector<double>> layer1(nU1 * nU0, std::vector<double>(nPoints1));
	double argMin0, argMin1, argDelta0, argDelta1;

	//initializing model
	AssignMinAndDelta(featureMin, featureMax, nPoints0, argMin0, argDelta0);
	AssignMinAndDelta(targetMin, targetMax, nPoints1, argMin1, argDelta1);
	MakeRandomLayer(layer0, targetMin, targetMax, rnd);
	MakeRandomLayer(layer1, targetMin, targetMax, rnd);

	//auxiliary buffers, needed only for training
	std::vector<int> indexes0(nU0 * nFeatures);
	std::vector<int> indexes1(nU1 * nU0);
	std::vector<double> offsets0(nU0 * nFeatures);
	std::vector<double> offsets1(nU1 * nU0);

	//predictions in layers
	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);

	//derivative matrices for layers, we need them only for upper layers
	//std::vector<double> derivatives1(nU0);
	std::vector<std::vector<double>> derivatives1(nU1, std::vector<double>(nU0));

	//back prop updates for layers
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	//adaptive domains for layers
	std::vector<double> xmin1(nU0, targetMin);
	std::vector<double> xmax1(nU0, targetMax);
	std::vector<double> deltax1(nU0);

	std::vector<double> prediction(nValidationRecords);
	printf("Targets are determinants of 4 * 4 random matrices, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_training[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				if (x > xmax1[k]) { xmax1[k] = x; }
				else if (x < xmin1[k]) { xmin1[k] = x; }
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
			}
			for (int k = 0; k < nU1; ++k) {
				models1[k] = 0.0;
				for (int j = 0; j < nU0; ++j) {
					//can be concurrent call within nested loops
					models1[k] += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				models1[k] /= nU0;
			}

			//back propagation
			//all derivatives can be concurrent
			for (int j = 0; j < nU0; ++j) {
				deltax1[j] = (xmax1[j] - xmin1[j]) / (nPoints1 - 1);
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					derivatives1[k][j] = ComputeDerivative(layer1, indexes1, k * nU0 + j, deltax1[j]);
				}
			}
			deltas1[0] = alpha * (targets_training[record] - models1[0]);

			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives1[i][j] * deltas1[i];
				}
				deltas0[j] /= nU1;
			}

			//all updates can be concurrent
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					Update(deltas1[k], layer1, indexes1, offsets1, k * nU0 + j);
				}
			}
			for (int k = 0; k < nU0; ++k) {
				for (int j = 0; j < nFeatures; ++j) {
					Update(deltas0[k], layer0, indexes0, offsets0, k * nFeatures + j);
				}
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Predict(features_validation[record][j], argMin0, argDelta0, layer0, k * nFeatures + j);
				}
				x /= nFeatures;
				//clipping, since it is validation, we don't change definitions
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
				if (models0[k] < targetMin) models0[k] = targetMin;
				if (models0[k] > targetMax) models0[k] = targetMax;
			}
			for (int k = 0; k < nU1; ++k) {
				models1[k] = 0.0;
				for (int j = 0; j < nU0; ++j) {
					//can be concurrent call within nested loops
					models1[k] += Predict(models0[j], argMin1, argDelta1, layer1, k * nU0 + j);
				}
				models1[k] /= nU0;
			}

			prediction[record] = models1[0];
		}

		double pearson = Pearson(prediction, targets_validation);
		current_time = clock();
		printf("Epoch %d, Pearson for validation: %f, time %2.3f\n", epoch, pearson,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);
		if (pearson >= termination) break;
	}

	NormalizeLayer(layer0, nU0, nFeatures, xmin1, xmax1, targetMin, targetMax);

	//validation after renormalization
	for (int record = 0; record < nValidationRecords; ++record) {
		for (int k = 0; k < nU0; ++k) {
			double x = 0.0;
			for (int j = 0; j < nFeatures; ++j) {
				//can be concurrent call within nested loops
				x += Predict(features_validation[record][j],
					argMin0, argDelta0, layer0, k * nFeatures + j);
			}
			x /= nFeatures;
			//clipping, since it is validation, we don't change definitions
			models0[k] = x;
			if (models0[k] < targetMin) models0[k] = targetMin;
			if (models0[k] > targetMax) models0[k] = targetMax;
		}
		for (int k = 0; k < nU1; ++k) {
			models1[k] = 0.0;
			for (int j = 0; j < nU0; ++j) {
				//can be concurrent call within nested loops
				models1[k] += Predict(models0[j], argMin1, argDelta1, layer1, k * nU0 + j);
			}
			models1[k] /= nU0;
		}
		prediction[record] = models1[0];
	}

	double pearson = Pearson(prediction, targets_validation);
	printf("Pearson after reformatting:      %f\n\n", pearson);
}

//Modeling of areas of random triangles
//This is easy training, the role of this test only to show how to use API.
void AreasOfTriangles() {
	//parameters of dataset
	const int nFeatures = 6;
	const int nTrainingRecords = 10'000;
	const int nValidationRecords = 2'000;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double targetMin = 0.0;
	const double targetMax = 40.0;

	std::random_device rd;
	std::mt19937 rng(rd());

	//making datasets
	auto features_training = MakeRandomMatrixForTriangles(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = MakeRandomMatrixForTriangles(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto targets_training = ComputeAreasOfTriangles(features_training);
	auto targets_validation = ComputeAreasOfTriangles(features_validation);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	//configuration of network
	const int nU0 = 50;
	const int nU1 = 10;
	const int nU2 = 4;
	const int nU3 = 1;
	const int nPoints0 = 2;
	const int nPoints1 = 12;
	const int nPoints2 = 12;
	const int nPoints3 = 22;
	const double alpha = 0.05;
	const int nEpochs = 32;
	const double termination = 0.99;

	std::vector<std::vector<double>> layer0(nU0 * nFeatures, std::vector<double>(nPoints0));
	std::vector<std::vector<double>> layer1(nU1 * nU0, std::vector<double>(nPoints1));
	std::vector<std::vector<double>> layer2(nU2 * nU1, std::vector<double>(nPoints2));
	std::vector<std::vector<double>> layer3(nU3 * nU2, std::vector<double>(nPoints3));
	double argMin0, argMin1, argMin2, argMin3, argDelta0, argDelta1, argDelta2, argDelta3;

	//initializing model
	AssignMinAndDelta(featureMin, featureMax, nPoints0, argMin0, argDelta0);
	AssignMinAndDelta(targetMin, targetMax, nPoints1, argMin1, argDelta1);
	AssignMinAndDelta(targetMin, targetMax, nPoints2, argMin2, argDelta2);
	AssignMinAndDelta(targetMin, targetMax, nPoints3, argMin3, argDelta3);

	MakeRandomLayer(layer0, targetMin, targetMax, rng);
	MakeRandomLayer(layer1, targetMin, targetMax, rng);
	MakeRandomLayer(layer2, targetMin, targetMax, rng);
	MakeRandomLayer(layer3, targetMin, targetMax, rng);

	//auxiliary buffers, needed only for training
	std::vector<int> indexes0(nU0 * nFeatures);
	std::vector<int> indexes1(nU1 * nU0);
	std::vector<int> indexes2(nU2 * nU1);
	std::vector<int> indexes3(nU3 * nU2);
	std::vector<double> offsets0(nU0 * nFeatures);
	std::vector<double> offsets1(nU1 * nU0);
	std::vector<double> offsets2(nU2 * nU1);
	std::vector<double> offsets3(nU3 * nU2);

	//auxiliary buffers
	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);
	std::vector<double> models3(nU3);

	std::vector<std::vector<double>> derivatives3(nU3, std::vector<double>(nU2));
	std::vector<std::vector<double>> derivatives2(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives1(nU1, std::vector<double>(nU0));

	std::vector<double> deltas3(nU3);
	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	//adaptive domains for layers
	std::vector<double> xmin1(nU0, targetMin);
	std::vector<double> xmax1(nU0, targetMax);
	std::vector<double> deltax1(nU0);

	std::vector<double> xmin2(nU1, targetMin);
	std::vector<double> xmax2(nU1, targetMax);
	std::vector<double> deltax2(nU1);

	std::vector<double> xmin3(nU2, targetMin);
	std::vector<double> xmax3(nU2, targetMax);
	std::vector<double> deltax3(nU2);

	auto v = std::vector<double>(nValidationRecords);

	printf("Targets are areas of random triangles, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass layer by layer
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_training[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				if (x > xmax1[k]) { xmax1[k] = x; }
				else if (x < xmin1[k]) { xmin1[k] = x; }
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				if (x > xmax2[k]) { xmax2[k] = x; }
				else if (x < xmin2[k]) { xmin2[k] = x; }
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
			}
			for (int k = 0; k < nU2; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU1; ++j) {
					x += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				x /= nU1;
				if (x > xmax3[k]) { xmax3[k] = x; }
				else if (x < xmin3[k]) { xmin3[k] = x; }
				models2[k] = (targetMax - targetMin) * (x - xmin3[k]) / (xmax3[k] - xmin3[k]) + targetMin;
			}
			for (int k = 0; k < nU3; ++k) {
				models3[k] = 0.0;
				for (int j = 0; j < nU2; ++j) {
					models3[k] += Forward(models2[j], argMin3, argDelta3, layer3, indexes3,
						offsets3, k * nU2 + j);
				}
				models3[k] /= nU2;
			}
			//end of forward pass

			//compute all derivative matrices
			for (int j = 0; j < nU2; ++j) {
				deltax3[j] = (xmax3[j] - xmin3[j]) / (nPoints3 - 1);
			}
			for (int k = 0; k < nU3; ++k) {
				for (int j = 0; j < nU2; ++j) {
					derivatives3[k][j] = ComputeDerivative(layer3, indexes3, k * nU2 + j, deltax3[j]);
				}
			}
			for (int j = 0; j < nU1; ++j) {
				deltax2[j] = (xmax2[j] - xmin2[j]) / (nPoints2 - 1);
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					derivatives2[k][j] = ComputeDerivative(layer2, indexes2, k * nU1 + j, deltax2[j]);
				}
			}
			for (int j = 0; j < nU0; ++j) {
				deltax1[j] = (xmax1[j] - xmin1[j]) / (nPoints1 - 1);
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					derivatives1[k][j] = ComputeDerivative(layer1, indexes1, k * nU0 + j, deltax1[j]);
				}
			}

			//compute all delta vectors for each layer
			deltas3[0] = alpha * (targets_training[record] - models3[0]);  //first one is scalar

			for (int j = 0; j < nU2; ++j) {
				deltas2[j] = 0.0;
				for (int i = 0; i < nU3; ++i) {
					deltas2[j] += derivatives3[i][j] * deltas3[i];
				}
				deltas2[j] /= nU3;
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives2[i][j] * deltas2[i];
				}
				deltas1[j] /= nU2;
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives1[i][j] * deltas1[i];
				}
				deltas0[j] /= nU1;
			}

			//step: update all layers by deltas
			for (int k = 0; k < nU3; ++k) {
				for (int j = 0; j < nU2; ++j) {
					Update(deltas3[k], layer3, indexes3, offsets3, k * nU2 + j);
				}
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					Update(deltas2[k], layer2, indexes2, offsets2, k* nU1 + j);
				}
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					Update(deltas1[k], layer1, indexes1, offsets1, k * nU0 + j);
				}
			}
			for (int k = 0; k < nU0; ++k) {
				for (int j = 0; j < nFeatures; ++j) {
					Update(deltas0[k], layer0, indexes0, offsets0, k * nFeatures + j);
				}
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_validation[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
				if (models0[k] < targetMin) models0[k] = targetMin;
				if (models0[k] > targetMax) models0[k] = targetMax;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
				if (models1[k] < targetMin) models1[k] = targetMin;
				if (models1[k] > targetMax) models1[k] = targetMax;
			}
			for (int k = 0; k < nU2; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU1; ++j) {
					x += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				x /= nU1;
				models2[k] = (targetMax - targetMin) * (x - xmin3[k]) / (xmax3[k] - xmin3[k]) + targetMin;
				if (models2[k] < targetMin) models2[k] = targetMin;
				if (models2[k] > targetMax) models2[k] = targetMax;
			}
			for (int k = 0; k < nU3; ++k) {
				models3[k] = 0.0;
				for (int j = 0; j < nU2; ++j) {
					models3[k] += Forward(models2[j], argMin3, argDelta3, layer3, indexes3,
						offsets3, k * nU2 + j);
				}
				models3[k] /= nU2;
			}
			v[record] = models3[0];
		}

		double pearson = Pearson(v, targets_validation);

		current_time = clock();
		printf("Epoch %d, Pearson for validation: %f, time %2.3f\n", epoch, pearson,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);
		if (pearson >= termination) break;
	}

	NormalizeLayer(layer0, nU0, nFeatures, xmin1, xmax1, targetMin, targetMax);
	NormalizeLayer(layer1, nU1, nU0, xmin2, xmax2, targetMin, targetMax);
	NormalizeLayer(layer2, nU2, nU1, xmin3, xmax3, targetMin, targetMax);

	//validation after renormalization
	for (int record = 0; record < nValidationRecords; ++record) {
		for (int k = 0; k < nU0; ++k) {
			double x = 0.0;
			for (int j = 0; j < nFeatures; ++j) {
				//can be concurrent call within nested loops
				x += Predict(features_validation[record][j],
					argMin0, argDelta0, layer0, k * nFeatures + j);
			}
			x /= nFeatures;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models0[k] = x;
		}
		for (int k = 0; k < nU1; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU0; ++j) {
				x += Predict(models0[j], argMin1, argDelta1, layer1, k * nU0 + j);
			}
			x /= nU0;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models1[k] = x;
		}
		for (int k = 0; k < nU2; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU1; ++j) {
				x += Predict(models1[j], argMin2, argDelta2, layer2, k * nU1 + j);
			}
			x /= nU1;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models2[k] = x;
		}
		for (int k = 0; k < nU3; ++k) {
			models3[k] = 0.0;
			for (int j = 0; j < nU2; ++j) {
				models3[k] += Predict(models2[j], argMin3, argDelta3, layer3, k * nU2 + j);
			}
			models3[k] /= nU2;
		}
		v[record] = models3[0];
	}
	double pearson = Pearson(v, targets_validation);
	printf("Pearson after reformatting:      %f\n\n", pearson);
}

//Prediction of lengths of medians of random triangles. Vector target.
//Another easy test, only demo of using API. 
void Medians() {
	//data
	const int nTrainingRecords = 10'000;
	const int nValidationRecords = 2'000;
	const int nFeatures = 6;
	const int nTargets = 3;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double targetMin = 0;
	const double targetMax = 12.0;

	std::random_device rd;
	std::mt19937 rng(rd());

	//data generation
	auto features_training = GenerateInputsMedians(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = GenerateInputsMedians(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto targets_training = ComputeTargetsMedians(features_training);
	auto targets_validation = ComputeTargetsMedians(features_validation);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	//network configuration
	const int nU0 = 20;
	const int nU1 = 10;
	const int nU2 = 4;
	const int nU3 = nTargets;
	const int nPoints0 = 2;
	const int nPoints1 = 12;
	const int nPoints2 = 12;
	const int nPoints3 = 22;
	const double alpha = 0.2;
	const int nEpochs = 64;
	const double termination = 0.985;

	std::vector<std::vector<double>> layer0(nU0 * nFeatures, std::vector<double>(nPoints0));
	std::vector<std::vector<double>> layer1(nU1 * nU0, std::vector<double>(nPoints1));
	std::vector<std::vector<double>> layer2(nU2 * nU1, std::vector<double>(nPoints2));
	std::vector<std::vector<double>> layer3(nU3 * nU2, std::vector<double>(nPoints3));
	double argMin0, argMin1, argMin2, argMin3, argDelta0, argDelta1, argDelta2, argDelta3;

	//initializing model
	AssignMinAndDelta(featureMin, featureMax, nPoints0, argMin0, argDelta0);
	AssignMinAndDelta(targetMin, targetMax, nPoints1, argMin1, argDelta1);
	AssignMinAndDelta(targetMin, targetMax, nPoints2, argMin2, argDelta2);
	AssignMinAndDelta(targetMin, targetMax, nPoints3, argMin3, argDelta3);

	MakeRandomLayer(layer0, targetMin, targetMax, rng);
	MakeRandomLayer(layer1, targetMin, targetMax, rng);
	MakeRandomLayer(layer2, targetMin, targetMax, rng);
	MakeRandomLayer(layer3, targetMin, targetMax, rng);

	//auxiliary buffers, needed only for training
	std::vector<int> indexes0(nU0 * nFeatures);
	std::vector<int> indexes1(nU1 * nU0);
	std::vector<int> indexes2(nU2 * nU1);
	std::vector<int> indexes3(nU3 * nU2);
	std::vector<double> offsets0(nU0 * nFeatures);
	std::vector<double> offsets1(nU1 * nU0);
	std::vector<double> offsets2(nU2 * nU1);
	std::vector<double> offsets3(nU3 * nU2);

	//auxiliary buffers
	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);
	std::vector<double> models3(nU3);

	std::vector<std::vector<double>> derivatives3(nU3, std::vector<double>(nU2));
	std::vector<std::vector<double>> derivatives2(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives1(nU1, std::vector<double>(nU0));

	std::vector<double> deltas3(nU3);
	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	auto actual0 = std::vector<double>(nValidationRecords);
	auto actual1 = std::vector<double>(nValidationRecords);
	auto actual2 = std::vector<double>(nValidationRecords);

	auto computed0 = std::vector<double>(nValidationRecords);
	auto computed1 = std::vector<double>(nValidationRecords);
	auto computed2 = std::vector<double>(nValidationRecords);

	//adaptive domains for layers
	std::vector<double> xmin1(nU0, targetMin);
	std::vector<double> xmax1(nU0, targetMax);
	std::vector<double> deltax1(nU0);

	std::vector<double> xmin2(nU1, targetMin);
	std::vector<double> xmax2(nU1, targetMax);
	std::vector<double> deltax2(nU1);

	std::vector<double> xmin3(nU2, targetMin);
	std::vector<double> xmax3(nU2, targetMax);
	std::vector<double> deltax3(nU2);

	printf("Targets are medians of random triangles, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass layer by layer
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_training[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				if (x > xmax1[k]) { xmax1[k] = x; }
				else if (x < xmin1[k]) { xmin1[k] = x; }
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				if (x > xmax2[k]) { xmax2[k] = x; }
				else if (x < xmin2[k]) { xmin2[k] = x; }
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
			}
			for (int k = 0; k < nU2; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU1; ++j) {
					x += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				x /= nU1;
				if (x > xmax3[k]) { xmax3[k] = x; }
				else if (x < xmin3[k]) { xmin3[k] = x; }
				models2[k] = (targetMax - targetMin) * (x - xmin3[k]) / (xmax3[k] - xmin3[k]) + targetMin;
			}
			for (int k = 0; k < nU3; ++k) {
				models3[k] = 0.0;
				for (int j = 0; j < nU2; ++j) {
					models3[k] += Forward(models2[j], argMin3, argDelta3, layer3, indexes3,
						offsets3, k * nU2 + j);
				}
				models3[k] /= nU2;
			}
			//end of forward pass

			//compute all derivative matrices
			for (int j = 0; j < nU2; ++j) {
				deltax3[j] = (xmax3[j] - xmin3[j]) / (nPoints3 - 1);
			}
			for (int k = 0; k < nU3; ++k) {
				for (int j = 0; j < nU2; ++j) {
					derivatives3[k][j] = ComputeDerivative(layer3, indexes3, k * nU2 + j, deltax3[j]);

				}
			}
			for (int j = 0; j < nU1; ++j) {
				deltax2[j] = (xmax2[j] - xmin2[j]) / (nPoints2 - 1);
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					derivatives2[k][j] = ComputeDerivative(layer2, indexes2, k * nU1 + j, deltax2[j]);

				}
			}
			for (int j = 0; j < nU0; ++j) {
				deltax1[j] = (xmax1[j] - xmin1[j]) / (nPoints1 - 1);
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					derivatives1[k][j] = ComputeDerivative(layer1, indexes1, k * nU0 + j, deltax1[j]);
				}
			}

			//compute all deltas for all updates
			for (int j = 0; j < nU3; ++j) {
				deltas3[j] = (targets_training[record][j] - models3[j]) * alpha;
			}

			for (int j = 0; j < nU2; ++j) {
				deltas2[j] = 0.0;
				for (int i = 0; i < nU3; ++i) {
					deltas2[j] += derivatives3[i][j] * deltas3[i];
				}
				deltas2[j] /= nU3;
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives2[i][j] * deltas2[i];
				}
				deltas1[j] /= nU2;
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives1[i][j] * deltas1[i];
				}
				deltas0[j] /= nU1;
			}

			//step: update all layers by deltas
			for (int k = 0; k < nU3; ++k) {
				for (int j = 0; j < nU2; ++j) {
					Update(deltas3[k], layer3, indexes3, offsets3, k* nU2 + j);
				}
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					Update(deltas2[k], layer2, indexes2, offsets2, k* nU1 + j);
				}
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					Update(deltas1[k], layer1, indexes1, offsets1, k * nU0 + j);
				}
			}
			for (int k = 0; k < nU0; ++k) {
				for (int j = 0; j < nFeatures; ++j) {
					Update(deltas0[k], layer0, indexes0, offsets0, k* nFeatures + j);
				}
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_validation[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
				if (models0[k] < targetMin) models0[k] = targetMin;
				if (models0[k] > targetMax) models0[k] = targetMax;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
				if (models1[k] < targetMin) models1[k] = targetMin;
				if (models1[k] > targetMax) models1[k] = targetMax;
			}
			for (int k = 0; k < nU2; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU1; ++j) {
					x += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				x /= nU1;
				models2[k] = (targetMax - targetMin) * (x - xmin3[k]) / (xmax3[k] - xmin3[k]) + targetMin;
				if (models2[k] < targetMin) models2[k] = targetMin;
				if (models2[k] > targetMax) models2[k] = targetMax;
			}
			for (int k = 0; k < nU3; ++k) {
				models3[k] = 0.0;
				for (int j = 0; j < nU2; ++j) {
					models3[k] += Forward(models2[j], argMin3, argDelta3, layer3, indexes3,
						offsets3, k * nU2 + j);
				}
				models3[k] /= nU2;
			}

			actual0[record] = targets_validation[record][0];
			actual1[record] = targets_validation[record][1];
			actual2[record] = targets_validation[record][2];

			computed0[record] = models3[0];
			computed1[record] = models3[1];
			computed2[record] = models3[2];
		}

		//pearsons for correlated targets
		double p1 = Pearson(computed0, actual0);
		double p2 = Pearson(computed1, actual1);
		double p3 = Pearson(computed2, actual2);

		current_time = clock();
		printf("Epoch %d, Pearsons for validation: %f, %f, %f, time %2.3f\n", epoch, p1, p2, p3,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);

		if (p1 > termination && p2 > termination && p3 > termination) break;
	}

	NormalizeLayer(layer0, nU0, nFeatures, xmin1, xmax1, targetMin, targetMax);
	NormalizeLayer(layer1, nU1, nU0, xmin2, xmax2, targetMin, targetMax);
	NormalizeLayer(layer2, nU2, nU1, xmin3, xmax3, targetMin, targetMax);

	//validation after renormalization
	for (int record = 0; record < nValidationRecords; ++record) {
		for (int k = 0; k < nU0; ++k) {
			double x = 0.0;
			for (int j = 0; j < nFeatures; ++j) {
				//can be concurrent call within nested loops
				x += Predict(features_validation[record][j],
					argMin0, argDelta0, layer0, k * nFeatures + j);
			}
			x /= nFeatures;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models0[k] = x;
		}
		for (int k = 0; k < nU1; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU0; ++j) {
				x += Predict(models0[j], argMin1, argDelta1, layer1, k * nU0 + j);
			}
			x /= nU0;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models1[k] = x;
		}
		for (int k = 0; k < nU2; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU1; ++j) {
				x += Predict(models1[j], argMin2, argDelta2, layer2, k * nU1 + j);
			}
			x /= nU1;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models2[k] = x;
		}
		for (int k = 0; k < nU3; ++k) {
			models3[k] = 0.0;
			for (int j = 0; j < nU2; ++j) {
				models3[k] += Predict(models2[j], argMin3, argDelta3, layer3, k * nU2 + j);
			}
			models3[k] /= nU2;
		}

		actual0[record] = targets_validation[record][0];
		actual1[record] = targets_validation[record][1];
		actual2[record] = targets_validation[record][2];

		computed0[record] = models3[0];
		computed1[record] = models3[1];
		computed2[record] = models3[2];
	}

	//pearsons for correlated targets
	double p1 = Pearson(computed0, actual0);
	double p2 = Pearson(computed1, actual1);
	double p3 = Pearson(computed2, actual2);

	printf("Pearsons after reformatting:      %f, %f, %f\n\n", p1, p2, p3);
}

//Prediction of quadratic form values
//It is a bit challenging and also can be compared to MATLAB, Keras, FastKAN and PyTorch 
void QuadraticForms() {
	//parameters of dataset
	const int nFeatures = 30;
	const int nTrainingRecords = 50'000;
	const int nValidationRecords = 5'000;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double targetMin = -2000.0;
	const double targetMax = 2000.0;

	std::random_device rd;
	std::mt19937 rng(rd());

	//making datasets
	auto features_training = MakeFeaturesForQuadraticForm(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = MakeFeaturesForQuadraticForm(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto M = MakeSymmetricMatrix(nFeatures, rng);
	auto targets_training = ComputeQuadraticForm(features_training, M);
	auto targets_validation = ComputeQuadraticForm(features_validation, M);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	//configuration of network
	const int nU0 = 30;
	const int nU1 = 10;
	const int nU2 = 8;
	const int nU3 = 1;
	const int nPoints0 = 3;
	const int nPoints1 = 5;
	const int nPoints2 = 8;
	const int nPoints3 = 12;
	const double alpha = 0.1;
	const int nEpochs = 32;
	const double termination = 0.99;

	std::vector<std::vector<double>> layer0(nU0 * nFeatures, std::vector<double>(nPoints0));
	std::vector<std::vector<double>> layer1(nU1 * nU0, std::vector<double>(nPoints1));
	std::vector<std::vector<double>> layer2(nU2 * nU1, std::vector<double>(nPoints2));
	std::vector<std::vector<double>> layer3(nU3 * nU2, std::vector<double>(nPoints3));
	double argMin0, argMin1, argMin2, argMin3, argDelta0, argDelta1, argDelta2, argDelta3;

	//initializing model
	AssignMinAndDelta(featureMin, featureMax, nPoints0, argMin0, argDelta0);
	AssignMinAndDelta(targetMin, targetMax, nPoints1, argMin1, argDelta1);
	AssignMinAndDelta(targetMin, targetMax, nPoints2, argMin2, argDelta2);
	AssignMinAndDelta(targetMin, targetMax, nPoints3, argMin3, argDelta3);

	MakeRandomLayer(layer0, targetMin, targetMax, rng);
	MakeRandomLayer(layer1, targetMin, targetMax, rng);
	MakeRandomLayer(layer2, targetMin, targetMax, rng);
	MakeRandomLayer(layer3, targetMin, targetMax, rng);

	//auxiliary buffers
	std::vector<int> indexes0(nU0 * nFeatures);
	std::vector<int> indexes1(nU1 * nU0);
	std::vector<int> indexes2(nU2 * nU1);
	std::vector<int> indexes3(nU3 * nU2);
	std::vector<double> offsets0(nU0 * nFeatures);
	std::vector<double> offsets1(nU1 * nU0);
	std::vector<double> offsets2(nU2 * nU1);
	std::vector<double> offsets3(nU3 * nU2);

	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);
	std::vector<double> models3(nU3);

	std::vector<std::vector<double>> derivatives3(nU3, std::vector<double>(nU2));
	std::vector<std::vector<double>> derivatives2(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives1(nU1, std::vector<double>(nU0));

	std::vector<double> deltas3(nU3);
	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	//adaptive domains for layers
	std::vector<double> xmin1(nU0, targetMin);
	std::vector<double> xmax1(nU0, targetMax);
	std::vector<double> deltax1(nU0);

	std::vector<double> xmin2(nU1, targetMin);
	std::vector<double> xmax2(nU1, targetMax);
	std::vector<double> deltax2(nU1);

	std::vector<double> xmin3(nU2, targetMin);
	std::vector<double> xmax3(nU2, targetMax);
	std::vector<double> deltax3(nU2);

	auto v = std::vector<double>(nValidationRecords);

	printf("Targets are results for quadratic form, %d training records, %d features\n", nTrainingRecords, nFeatures);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass layer by layer
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_training[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				if (x > xmax1[k]) { xmax1[k] = x; }
				else if (x < xmin1[k]) { xmin1[k] = x; }
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				if (x > xmax2[k]) { xmax2[k] = x; }
				else if (x < xmin2[k]) { xmin2[k] = x; }
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
			}
			for (int k = 0; k < nU2; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU1; ++j) {
					x += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				x /= nU1;
				if (x > xmax3[k]) { xmax3[k] = x; }
				else if (x < xmin3[k]) { xmin3[k] = x; }
				models2[k] = (targetMax - targetMin) * (x - xmin3[k]) / (xmax3[k] - xmin3[k]) + targetMin;
			}
			for (int k = 0; k < nU3; ++k) {
				models3[k] = 0.0;
				for (int j = 0; j < nU2; ++j) {
					models3[k] += Forward(models2[j], argMin3, argDelta3, layer3, indexes3,
						offsets3, k * nU2 + j);
				}
				models3[k] /= nU2;
			}
			//end of forward pass

			//compute all derivative matrices
			for (int j = 0; j < nU2; ++j) {
				deltax3[j] = (xmax3[j] - xmin3[j]) / (nPoints3 - 1);
			}
			for (int k = 0; k < nU3; ++k) {
				for (int j = 0; j < nU2; ++j) {
					derivatives3[k][j] = ComputeDerivative(layer3, indexes3, k * nU2 + j, deltax3[j]);
				}
			}
			for (int j = 0; j < nU1; ++j) {
				deltax2[j] = (xmax2[j] - xmin2[j]) / (nPoints2 - 1);
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					derivatives2[k][j] = ComputeDerivative(layer2, indexes2, k * nU1 + j, deltax2[j]);
				}
			}
			for (int j = 0; j < nU0; ++j) {
				deltax1[j] = (xmax1[j] - xmin1[j]) / (nPoints1 - 1);
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					derivatives1[k][j] = ComputeDerivative(layer1, indexes1, k * nU0 + j, deltax1[j]);
				}
			}

			//compute all delta vectors for each layer
			deltas3[0] = alpha * (targets_training[record] - models3[0]);  //first one is scalar

			for (int j = 0; j < nU2; ++j) {
				deltas2[j] = 0.0;
				for (int i = 0; i < nU3; ++i) {
					deltas2[j] += derivatives3[i][j] * deltas3[i];
				}
				deltas2[j] /= nU3;
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives2[i][j] * deltas2[i];
				}
				deltas1[j] /= nU2;
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives1[i][j] * deltas1[i];
				}
				deltas0[j] /= nU1;
			}

			//step: update all layers by deltas
			for (int k = 0; k < nU3; ++k) {
				for (int j = 0; j < nU2; ++j) {
					Update(deltas3[k], layer3, indexes3, offsets3, k * nU2 + j);
				}
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					Update(deltas2[k], layer2, indexes2, offsets2, k* nU1 + j);
				}
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					Update(deltas1[k], layer1, indexes1, offsets1, k* nU0 + j);
				}
			}
			for (int k = 0; k < nU0; ++k) {
				for (int j = 0; j < nFeatures; ++j) {
					Update(deltas0[k], layer0, indexes0, offsets0, k* nFeatures + j);
				}
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_validation[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
				if (models0[k] < targetMin) models0[k] = targetMin;
				if (models0[k] > targetMax) models0[k] = targetMax;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
				if (models1[k] < targetMin) models1[k] = targetMin;
				if (models1[k] > targetMax) models1[k] = targetMax;
			}
			for (int k = 0; k < nU2; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU1; ++j) {
					x += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				x /= nU1;
				models2[k] = (targetMax - targetMin) * (x - xmin3[k]) / (xmax3[k] - xmin3[k]) + targetMin;
				if (models2[k] < targetMin) models2[k] = targetMin;
				if (models2[k] > targetMax) models2[k] = targetMax;
			}
			for (int k = 0; k < nU3; ++k) {
				models3[k] = 0.0;
				for (int j = 0; j < nU2; ++j) {
					models3[k] += Forward(models2[j], argMin3, argDelta3, layer3, indexes3,
						offsets3, k * nU2 + j);
				}
				models3[k] /= nU2;
			}
			v[record] = models3[0];
		}

		double pearson = Pearson(v, targets_validation);

		current_time = clock();
		printf("Epoch %d, Pearson for validation: %f, time %2.3f\n", epoch, pearson,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);
		if (pearson >= termination) break;
	}

	NormalizeLayer(layer0, nU0, nFeatures, xmin1, xmax1, targetMin, targetMax);
	NormalizeLayer(layer1, nU1, nU0, xmin2, xmax2, targetMin, targetMax);
	NormalizeLayer(layer2, nU2, nU1, xmin3, xmax3, targetMin, targetMax);

	//validation after renormalization
	for (int record = 0; record < nValidationRecords; ++record) {
		for (int k = 0; k < nU0; ++k) {
			double x = 0.0;
			for (int j = 0; j < nFeatures; ++j) {
				//can be concurrent call within nested loops
				x += Predict(features_validation[record][j],
					argMin0, argDelta0, layer0, k * nFeatures + j);
			}
			x /= nFeatures;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models0[k] = x;
		}
		for (int k = 0; k < nU1; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU0; ++j) {
				x += Predict(models0[j], argMin1, argDelta1, layer1, k * nU0 + j);
			}
			x /= nU0;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models1[k] = x;
		}
		for (int k = 0; k < nU2; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU1; ++j) {
				x += Predict(models1[j], argMin2, argDelta2, layer2, k * nU1 + j);
			}
			x /= nU1;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models2[k] = x;
		}
		for (int k = 0; k < nU3; ++k) {
			models3[k] = 0.0;
			for (int j = 0; j < nU2; ++j) {
				models3[k] += Predict(models2[j], argMin3, argDelta3, layer3, k * nU2 + j);
			}
			models3[k] /= nU2;
		}
	}
	double pearson = Pearson(v, targets_validation);
	printf("Pearson after reformatting:      %f\n\n", pearson);
}

//Prediction of areas of faces of random tetrahedrons.
//This is also a challenging test. Half million records. Try to compare it to 
//MATLAB, Keras, FastKAN and PyTorch. This one needs 2 t0 5 seconds for training. 
void Tetrahedrons() {
	//data
	const int nTrainingRecords = 500'000;
	const int nValidationRecords = 50'000;
	const int nFeatures = 12;
	const int nTargets = 4;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double targetMin = 10.0;
	const double targetMax = 40.0;

	std::random_device rd;
	std::mt19937 rng(rd());

	//generation
	auto features_training = MakeRandomMatrix(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = MakeRandomMatrix(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto targets_training = ComputeTargetMatrix(features_training);
	auto targets_validation = ComputeTargetMatrix(features_validation);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	const int nU0 = 60;
	const int nU1 = 10;
	const int nU2 = nTargets;
	const double alpha = 0.2;
	const int nPoints0 = 2;
	const int nPoints1 = 12;
	const int nPoints2 = 22;
	const int nEpochs = 64;
	const double termination = 0.97;

	std::vector<std::vector<double>> layer0(nU0 * nFeatures, std::vector<double>(nPoints0));
	std::vector<std::vector<double>> layer1(nU1 * nU0, std::vector<double>(nPoints1));
	std::vector<std::vector<double>> layer2(nU2 * nU1, std::vector<double>(nPoints2));
	double argMin0, argMin1, argMin2, argDelta0, argDelta1, argDelta2;

	//initializing model
	AssignMinAndDelta(featureMin, featureMax, nPoints0, argMin0, argDelta0);
	AssignMinAndDelta(targetMin, targetMax, nPoints1, argMin1, argDelta1);
	AssignMinAndDelta(targetMin, targetMax, nPoints2, argMin2, argDelta2);

	MakeRandomLayer(layer0, targetMin, targetMax, rng);
	MakeRandomLayer(layer1, targetMin, targetMax, rng);
	MakeRandomLayer(layer2, targetMin, targetMax, rng);

	//auxiliary buffers
	std::vector<int> indexes0(nU0 * nFeatures);
	std::vector<int> indexes1(nU1 * nU0);
	std::vector<int> indexes2(nU2 * nU1);
	std::vector<double> offsets0(nU0 * nFeatures);
	std::vector<double> offsets1(nU1 * nU0);
	std::vector<double> offsets2(nU2 * nU1);

	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);

	std::vector<std::vector<double>> derivatives2(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives1(nU1, std::vector<double>(nU0));

	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	auto actual0 = std::vector<double>(nValidationRecords);
	auto actual1 = std::vector<double>(nValidationRecords);
	auto actual2 = std::vector<double>(nValidationRecords);
	auto actual3 = std::vector<double>(nValidationRecords);

	auto computed0 = std::vector<double>(nValidationRecords);
	auto computed1 = std::vector<double>(nValidationRecords);
	auto computed2 = std::vector<double>(nValidationRecords);
	auto computed3 = std::vector<double>(nValidationRecords);

	//adaptive domains for layers
	std::vector<double> xmin1(nU0, targetMin);
	std::vector<double> xmax1(nU0, targetMax);
	std::vector<double> deltax1(nU0);

	std::vector<double> xmin2(nU1, targetMin);
	std::vector<double> xmax2(nU1, targetMax);
	std::vector<double> deltax2(nU1);

	printf("Targets are areas of faces of random tetrahedrons, %d\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass layer by layer
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_training[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				if (x > xmax1[k]) { xmax1[k] = x; }
				else if (x < xmin1[k]) { xmin1[k] = x; }
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				if (x > xmax2[k]) { xmax2[k] = x; }
				else if (x < xmin2[k]) { xmin2[k] = x; }
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
			}
			for (int k = 0; k < nU2; ++k) {
				models2[k] = 0.0;
				for (int j = 0; j < nU1; ++j) {
					models2[k] += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);
				}
				models2[k] /= nU1;
			}

			//compute all derivative matrices
			for (int j = 0; j < nU1; ++j) {
				deltax2[j] = (xmax2[j] - xmin2[j]) / (nPoints2 - 1);
			}
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					derivatives2[k][j] = ComputeDerivative(layer2, indexes2, k * nU1 + j, deltax2[j]);
				}
			}
			for (int j = 0; j < nU0; ++j) {
				deltax1[j] = (xmax1[j] - xmin1[j]) / (nPoints1 - 1);
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					derivatives1[k][j] = ComputeDerivative(layer1, indexes1, k * nU0 + j, deltax1[j]);
				}
			}

			//compute deltas
			for (int j = 0; j < nU2; ++j) {
				deltas2[j] = (targets_training[record][j] - models2[j]) * alpha;
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives2[i][j] * deltas2[i];
				}
				deltas1[j] /= nU2;
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives1[i][j] * deltas1[i];
				}
				deltas0[j] /= nU1;
			}

			//step: update all layers
			for (int k = 0; k < nU2; ++k) {
				for (int j = 0; j < nU1; ++j) {
					Update(deltas2[k], layer2, indexes2, offsets2, k * nU1 + j);
				}
			}
			for (int k = 0; k < nU1; ++k) {
				for (int j = 0; j < nU0; ++j) {
					Update(deltas1[k], layer1, indexes1, offsets1, k * nU0 + j);
				}
			}
			for (int k = 0; k < nU0; ++k) {
				for (int j = 0; j < nFeatures; ++j) {
					Update(deltas0[k], layer0, indexes0, offsets0, k * nFeatures + j);
				}
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int k = 0; k < nU0; ++k) {
				double x = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					//can be concurrent call within nested loops
					x += Forward(features_validation[record][j], argMin0, argDelta0, layer0,
						indexes0, offsets0, k * nFeatures + j);
				}
				x /= nFeatures;
				models0[k] = (targetMax - targetMin) * (x - xmin1[k]) / (xmax1[k] - xmin1[k]) + targetMin;
				if (models0[k] < targetMin) models0[k] = targetMin;
				if (models0[k] > targetMax) models0[k] = targetMax;
			}
			for (int k = 0; k < nU1; ++k) {
				double x = 0.0;
				for (int j = 0; j < nU0; ++j) {
					x += Forward(models0[j], argMin1, argDelta1, layer1, indexes1,
						offsets1, k * nU0 + j);
				}
				x /= nU0;
				models1[k] = (targetMax - targetMin) * (x - xmin2[k]) / (xmax2[k] - xmin2[k]) + targetMin;
				if (models1[k] < targetMin) models1[k] = targetMin;
				if (models1[k] > targetMax) models1[k] = targetMax;
			}
			for (int k = 0; k < nU2; ++k) {
				models2[k] = 0.0;
				for (int j = 0; j < nU1; ++j) {
					models2[k] += Forward(models1[j], argMin2, argDelta2, layer2, indexes2,
						offsets2, k * nU1 + j);

				}
				models2[k] /= nU1;
			}

			actual0[record] = targets_validation[record][0];
			actual1[record] = targets_validation[record][1];
			actual2[record] = targets_validation[record][2];
			actual3[record] = targets_validation[record][3];

			computed0[record] = models2[0];
			computed1[record] = models2[1];
			computed2[record] = models2[2];
			computed3[record] = models2[3];
		}
		double p1 = Pearson(computed0, actual0);
		double p2 = Pearson(computed1, actual1);
		double p3 = Pearson(computed2, actual2);
		double p4 = Pearson(computed3, actual3);

		current_time = clock();
		printf("Epoch %d, Pearsons for validation: %f %f %f %f, time %2.3f\n", epoch, p1, p2, p3, p4,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);

		if (p1 > termination && p2 > termination && p3 > termination && p4 > termination) {
			break;
		}
	}

	NormalizeLayer(layer0, nU0, nFeatures, xmin1, xmax1, targetMin, targetMax);
	NormalizeLayer(layer1, nU1, nU0, xmin2, xmax2, targetMin, targetMax);

	//validation after renormalization
	for (int record = 0; record < nValidationRecords; ++record) {
		for (int k = 0; k < nU0; ++k) {
			double x = 0.0;
			for (int j = 0; j < nFeatures; ++j) {
				//can be concurrent call within nested loops
				x += Predict(features_validation[record][j],
					argMin0, argDelta0, layer0, k * nFeatures + j);
			}
			x /= nFeatures;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models0[k] = x;
		}
		for (int k = 0; k < nU1; ++k) {
			double x = 0.0;
			for (int j = 0; j < nU0; ++j) {
				x += Predict(models0[j], argMin1, argDelta1, layer1, k * nU0 + j);
			}
			x /= nU0;
			if (x < targetMin) { x = targetMin; }
			else if (x > targetMax) { x = targetMax; }
			models1[k] = x;
		}
		for (int k = 0; k < nU2; ++k) {
			models2[k] = 0.0;
			for (int j = 0; j < nU1; ++j) {
				models2[k] += Predict(models1[j], argMin2, argDelta2, layer2, k * nU1 + j);
			}
			models2[k] /= nU1;
		}

		actual0[record] = targets_validation[record][0];
		actual1[record] = targets_validation[record][1];
		actual2[record] = targets_validation[record][2];
		actual3[record] = targets_validation[record][3];

		computed0[record] = models2[0];
		computed1[record] = models2[1];
		computed2[record] = models2[2];
		computed3[record] = models2[3];
	}

	//pearsons for correlated targets
	double p1 = Pearson(computed0, actual0);
	double p2 = Pearson(computed1, actual1);
	double p3 = Pearson(computed2, actual2);
	double p4 = Pearson(computed3, actual3);

	printf("Pearson after reformatting:       %f %f %f %f\n\n", p1, p2, p3, p4);
}

// ----------------------------------------------------------------------------
// OO API verification example
//
// This example demonstrates how to use the KAN class.
//
// It is intentionally configured to produce the same numerical result as
// Determinants44(), the procedural C-style reference implementation.
//
// If both examples are initialized with the same random seed and the same
// hyperparameters, they should produce identical outputs (up to machine
// floating-point precision). This allows users to:
//
// • verify that the object-oriented implementation is mathematically
// equivalent to the reference implementation,
// • use the procedural version for study, optimization, or FPGA/RTL work,
// • use the KAN class for convenient CPU applications and further extension.
//
// The purpose of this example is correctness verification rather than
// concurrency or performance benchmarking.
// ----------------------------------------------------------------------------
void OODeterminants44() {
	const int nTrainingRecords = 100'000;
	const int nValidationRecords = 20'000;
	const int nMatrixSize = 4;
	const int nFeatures = nMatrixSize * nMatrixSize;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double targetMin = -10'000.0;
	const double targetMax = 10'000.0;
	const double termination = 0.97;
	const double alpha = 0.2;

	std::random_device rd;
	std::mt19937 rnd(rd());

	//data generation
	auto features_training = GenerateInput(nTrainingRecords, nFeatures, featureMin, featureMax, rnd);
	auto features_validation = GenerateInput(nValidationRecords, nFeatures, featureMin, featureMax, rnd);
	auto targets_training = ComputeDeterminantTarget(features_training, nMatrixSize);
	auto targets_validation = ComputeDeterminantTarget(features_validation, nMatrixSize);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	std::vector<double> prediction(nValidationRecords);
	KAN kan({ 16, 70, 1 }, { 4, 16 }, featureMin, featureMax, 
		targetMin, targetMax, targetMin, targetMax, alpha, rnd);

	printf("OO concurrent version\n");
	printf("Targets are determinants of 4 * 4 random matrices, %d training records\n", nTrainingRecords);
	std::vector<double> target(1);
	for (int epoch = 0; epoch < 8; ++epoch) {
		for (int record = 0; record < nTrainingRecords; ++record) {
			kan.Forward(features_training[record]);
			target[0] = targets_training[record];
			kan.Update(target); //passed parameter must be vector
		}
		for (int record = 0; record < nValidationRecords; ++record) {
			kan.Predict(features_validation[record]);
			const auto& response = kan.GetPrediction();
			prediction[record] = response[0];
		}
		double pearson = Pearson(prediction, targets_validation);
		current_time = clock();
		printf("Epoch %d, Pearson for validation: %f, time %2.3f\n", epoch, pearson,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);
		if (pearson >= termination) break;
	}

	kan.NormalizeLayers();

	for (int record = 0; record < nValidationRecords; ++record) {
		kan.Predict(features_validation[record]);
		const auto& response = kan.GetPrediction();
		prediction[record] = response[0];
	}

	double pearson = Pearson(prediction, targets_validation);
	printf("Pearson after reformatting:      %f\n\n", pearson);
}

//This demo shows how to split dataset into disjoints, train concurrently and 
//merge models. 
void DeterminantConcurrent() {
	const int nTrainingRecords = 100'000;
	const int nValidationRecords = 20'000;
	const int nMatrixSize = 4;
	const int nFeatures = nMatrixSize * nMatrixSize;
	const int nTargets = 1;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double domainMin = -10'000.0;
	const double domainMax = 10'000.0;
	const double alpha = 0.15;
	const int nDisjoints = 3;
	const int nDisjointSize = 38'000;
	const int nLoops = 9;

	//Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());

	//making datasets
	auto features_training = GenerateInput(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = GenerateInput(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto targets_training = ComputeDeterminantTarget(features_training, nMatrixSize);
	auto targets_validation = ComputeDeterminantTarget(features_validation, nMatrixSize);

	printf("Targets are determinants of 4 * 4 random matrices, %d training records\n", nTrainingRecords);
	printf("training is concurrent\n");
	try {
		auto tstart = std::chrono::high_resolution_clock::now();

		std::vector<KAN> kans;
		kans.reserve(nDisjoints);

		kans.emplace_back(KAN({ nFeatures, 70, nTargets }, { 4, 16 }, featureMin, featureMax,
			domainMin, domainMax, domainMin, domainMax, alpha, rng));

		for (int i = 1; i < nDisjoints; ++i) {
			kans.emplace_back(kans[0]);
		}

		std::vector<std::thread> threads;
		threads.reserve(nDisjoints);
		for (int loop = 0; loop < nLoops; ++loop) {
			threads.clear();
			for (int m = 0; m < nDisjoints; ++m) {
				threads.emplace_back([&, m]()
					{
						std::vector<double> target(1);
						int start = (loop * nDisjoints + m) * nDisjointSize % nTrainingRecords;
						for (int i = 0; i < nDisjointSize; ++i) {
							int idx = (start + i) % nTrainingRecords;
							kans[m].Forward(features_training[idx]);
							target[0] = targets_training[idx];
							kans[m].Update(target);
						}
					});
			}
			for (auto& t : threads)
				t.join();

			for (int m = 1; m < nDisjoints; ++m)
				kans[0].Accumulate(kans[m]);

			kans[0].Scale(1.0/(double)nDisjoints);

			for (int m = 1; m < nDisjoints; ++m)
				kans[m] = kans[0];

			auto tend = std::chrono::high_resolution_clock::now();
			auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tend - tstart);

			printf("Loop %d of %d, time %lld MS\n", loop + 1, nLoops, (long long)ms.count());
		}

		auto tend = std::chrono::high_resolution_clock::now();
		auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tend - tstart);
		printf("Training is completed for %lld MS\n", (long long)ms.count());

		//normalization of model
		kans[0].NormalizeLayers();

		std::vector<double> prediction(nValidationRecords);
		for (int record = 0; record < nValidationRecords; ++record) {
			kans[0].Predict(features_validation[record]);
			const auto& response = kans[0].GetPrediction();
			prediction[record] = response[0];
		}

		double pearson = Pearson(prediction, targets_validation);
		printf("Pearson after reformatting: %f\n\n", pearson);

	}
	catch (const std::exception& ex) {
		printf("%s\n", ex.what());
	}
	catch (...) {
		printf("Fatal\n");
	}
}

void TetrahedronConcurrent() {
	const int nTrainingRecords = 500'000;
	const int nValidationRecords = 50'000;
	const int nFeatures = 12;
	const int nTargets = 4;
	const double featureMin = 0.0;
	const double featureMax = 10.0;
	const double domainMin = 10.0;
	const double domainMax = 40.0;
	const double alpha = 0.2;
	const int nDisjoints = 10;
	const int nDisjointSize = 5'100;
	const int nLoops = 29;

	//Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());

	//generation
	auto features_training = MakeRandomMatrix(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = MakeRandomMatrix(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto targets_training = ComputeTargetMatrix(features_training);
	auto targets_validation = ComputeTargetMatrix(features_validation);

	printf("Targets are areas of faces of random tetrahedrons, %d training records\n", nTrainingRecords);
	printf("training is concurrent\n");
	try {
		auto tstart = std::chrono::high_resolution_clock::now();

		std::vector<KAN> kans;
		kans.reserve(nDisjoints);

		kans.emplace_back(KAN({ nFeatures, 60, 10 , nTargets }, { 2, 12, 22 }, featureMin, featureMax,
			domainMin, domainMax, domainMin, domainMax, alpha, rng));

		for (int i = 1; i < nDisjoints; ++i) {
			kans.emplace_back(kans[0]);
		}

		std::vector<std::thread> threads;
		threads.reserve(nDisjoints);
		for (int loop = 0; loop < nLoops; ++loop) {
			threads.clear();
			for (int m = 0; m < nDisjoints; ++m) {
				threads.emplace_back([&, m]()
					{
						int start = (loop * nDisjoints + m) * nDisjointSize % nTrainingRecords;
						for (int i = 0; i < nDisjointSize; ++i) {
							int idx = (start + i) % nTrainingRecords;
							kans[m].Forward(features_training[idx]);
							kans[m].Update(targets_training[idx]);
						}
					});
			}
			for (auto& t : threads)
				t.join();

			for (int m = 1; m < nDisjoints; ++m)
				kans[0].Accumulate(kans[m]);

			kans[0].Scale(1.0 / (double)nDisjoints);

			for (int m = 1; m < nDisjoints; ++m)
				kans[m] = kans[0];

			auto tend = std::chrono::high_resolution_clock::now();
			auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tend - tstart);

			printf("Loop %d of %d, time %lld MS\n", loop + 1, nLoops, (long long)ms.count());
		}

		auto tend = std::chrono::high_resolution_clock::now();
		auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tend - tstart);
		printf("Training is completed for %lld MS\n", (long long)ms.count());

		//normalization of model
		kans[0].NormalizeLayers();

		//validation
		std::vector<double> prediction1(nValidationRecords);
		std::vector<double> prediction2(nValidationRecords);
		std::vector<double> prediction3(nValidationRecords);
		std::vector<double> prediction4(nValidationRecords);
		//
		std::vector<double> target1(nValidationRecords);
		std::vector<double> target2(nValidationRecords);
		std::vector<double> target3(nValidationRecords);
		std::vector<double> target4(nValidationRecords);
		//
		for (int record = 0; record < nValidationRecords; ++record) {
			kans[0].Predict(features_validation[record]);
			const auto& response = kans[0].GetPrediction();
			prediction1[record] = response[0];
			prediction2[record] = response[1];
			prediction3[record] = response[2];
			prediction4[record] = response[3];
			//
			target1[record] = targets_validation[record][0];
			target2[record] = targets_validation[record][1];
			target3[record] = targets_validation[record][2];
			target4[record] = targets_validation[record][3];
		}

		double p1 = Pearson(prediction1, target1);
		double p2 = Pearson(prediction2, target2);
		double p3 = Pearson(prediction3, target3);
		double p4 = Pearson(prediction4, target4);
		printf("Accuracy: correlation with validation targets %f, %f, %f, %f\n",
			p1, p2, p3, p4);
		printf("\n\n");
	}
	catch (const std::exception& ex) {
		printf("%s\n", ex.what());
	}
	catch (...) {
		printf("Fatal\n");
	}
}

//these are unit tests
int main() {

	//sequential C versions
	Determinants44();
	AreasOfTriangles();
	Medians();
	QuadraticForms();
	Tetrahedrons();

	//concurrent C++ versions
	DeterminantConcurrent();
	TetrahedronConcurrent();
}

