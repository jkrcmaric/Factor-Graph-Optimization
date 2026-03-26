#include <iostream>
#include <random>
#include <vector>
#include <iomanip>

#include "../include/FactorGraph/FactorGraph.hpp"


// Helper to add Gaussian noise
double addNoise(double value, double stddev) {
    static std::mt19937 gen(42);
    std::normal_distribution<double> dist(0, stddev);
    return value + dist(gen);
}

int main() {
    FactorGraph graph;
    int max_window = 8;      // Keep only 5 poses in memory
    double step_size = 2.47;
    double noise_std = 0.15; // 15cm GNSS noise

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "--- Starting Sliding Window GNSS Simulation ---" << std::endl;
    std::cout << "Window Size: " << max_window << "\n" << std::endl;

    for (int i = 0; i < 50; ++i) {
        // 1. SIMULATE MEASUREMENT
        double gt_x = i * step_size;
        double obs_x = addNoise(gt_x, noise_std);
        double obs_y = addNoise(0.0, noise_std);
        
        // 2. ADD TO GRAPH
        // Initial guess is the noisy observation
        Pose3 new_pose(Eigen::Matrix3d::Identity(), Eigen::Vector3d(obs_x, obs_y, 0.0));
        graph.addNode(new_pose);

        // Add GNSS Factor to the LAST node added
        int current_node_idx = graph.getNodes().size() - 1;
        Eigen::Matrix3d gnss_cov = Eigen::Matrix3d::Identity() * (noise_std * noise_std);
        graph.addFactor(std::make_unique<GNSSFactor>(current_node_idx, Eigen::Vector3d(obs_x, obs_y, 0.0), gnss_cov));

        // 3. PRUNE (The Sliding Window Logic)
        if (graph.getNodes().size() > max_window) {
            // std::cout << "[Step " << i << "] Pruning oldest node..." << std::endl;
            graph.prune(); // This shifts indices and ensures a Prior is at index 0
        }

        // 4. REAL-TIME OPTIMIZATION
        // In real-time, we usually only do 1-3 iterations per step
        graph.optimize(3);

        // 5. PRINT STATUS
        int latest = graph.getNodes().size() - 1;
        double est_x = graph.getNodes()[latest].translation().x();
        std::cout << "Step: " << i << " | Nodes in Graph: " << graph.getNodes().size() 
                  << " | Latest Est X: " << est_x << " (GT: " << gt_x << ")" << std::endl;
    }

    return 0;
}