#include <iostream>

#include "../include/FactorGraph/FactorGraph.hpp"


// Class Pose3
// Constructors
Pose3::Pose3() : T_(Eigen::Matrix4d::Identity()) {}
Pose3::Pose3(const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
    T_.setIdentity();
    T_.block<3,3>(0,0) = R;
    T_.block<3,1>(0,3) = t;
}

// Accessors
Eigen::Vector3d Pose3::translation() const { return T_.block<3,1>(0,3); }
Eigen::Matrix3d Pose3::rotation() const { return T_.block<3,3>(0,0); }
Eigen::Matrix4d Pose3::matrix() const { return T_; }

void Pose3::boxplus(const Eigen::Vector<double, 6>& delta) {
    Eigen::Vector3d rho = delta.head<3>();
    Eigen::Vector3d phi = delta.tail<3>();

    // Convert rotation vector (phi) to Rotation Matrix using Rodrigues
    double theta = phi.norm();
    Eigen::Matrix3d dR;
    if (theta < 1e-6) {
        dR = Eigen::Matrix3d::Identity(); // Avoid division by zero
    } else {
        dR = Eigen::AngleAxisd(theta, phi.normalized()).toRotationMatrix();
    }

    // Simple update for the position (ignoring the V-matrix for now for GNSS-only)
    Eigen::Vector3d dt = rho; 

    // Construct delta transform and apply
    Eigen::Matrix4d dT = Eigen::Matrix4d::Identity();
    dT.block<3,3>(0,0) = dR;
    dT.block<3,1>(0,3) = dt;

    T_ = dT * T_; 
}

Eigen::Vector<double, 6> Pose3::boxminus(const Pose3& p2, const Pose3& p1) {
    Eigen::Vector<double, 6> delta;
    
    // Translation difference
    delta.head<3>() = p2.translation() - p1.translation();

    // Rotation difference (Log map)
    Eigen::Matrix3d relative_R = p2.rotation() * p1.rotation().transpose();
    Eigen::AngleAxisd aa(relative_R);
    delta.tail<3>() = aa.axis() * aa.angle();

    return delta;
}


// Class Factor
void Factor::setWeightMatrix(Eigen::MatrixXd W) { W_ = W; }
const Eigen::MatrixXd& Factor::getWeightMatrix() const { return W_; }

std::vector<int>& Factor::getConnectedNodes() { return connected_node_ids; }


// Class PriorFactor
PriorFactor::PriorFactor(int node_id, Pose3 fixed_pose, Eigen::Matrix<double, 6, 6> covariance) {
    connected_node_ids = {node_id};
    z_prior = fixed_pose;
    W_ = covariance.inverse(); 
}

Eigen::VectorXd PriorFactor::computeResidual(const std::vector<Pose3>& states) {
    Pose3 current_state = states[connected_node_ids[0]];
    // Use Boxminus: returns 6D vector [translation_err, rotation_err]
    return Pose3::boxminus(current_state, z_prior);
}

Eigen::MatrixXd PriorFactor::computeJacobian(const std::vector<Pose3>& states) {
    // A 6x6 Identity: the nudge maps 1-to-1 to the error
    return Eigen::Matrix<double, 6, 6>::Identity();
}


// Class GNSSFactor
GNSSFactor::GNSSFactor(int node_id, const Eigen::Vector3d& position, const Eigen::Matrix3d& covariance) {
    connected_node_ids = {node_id}; 
    z_gps_ = position; 
    W_ = covariance.inverse();
}

Eigen::VectorXd GNSSFactor::computeResidual(const std::vector<Pose3>& states) {
    Eigen::VectorXd current = states[connected_node_ids[0]].translation();

    return current - z_gps_;
}

Eigen::MatrixXd GNSSFactor::computeJacobian(const std::vector<Pose3>& states) {
    Eigen::Matrix<double, 3, 6> J;

    J.leftCols<3>() = Eigen::Matrix3d::Identity();
    J.rightCols<3>() = Eigen::Matrix3d::Zero();

    return J;
}


// Class FactorGraph
void FactorGraph::addNode(const Pose3& p) { nodes_.push_back(p); }
void FactorGraph::addFactor(std::unique_ptr<Factor> f) { factors_.push_back(std::move(f)); }

void FactorGraph::optimize(int max_iters) {
    double lambda = 1e-3; 
    
    for (int iter = 0; iter < max_iters; ++iter) {
        // Build H and g
        Eigen::SparseMatrix<double> H(nodes_.size() * 6, nodes_.size() * 6);
        Eigen::VectorXd g(nodes_.size() * 6);
        buildLinearSystem(H, g);

        double initial_error = calculateTotalError();

        // Try to solve and update
        // Apply LM damping: (H + lambda * diag(H))
        Eigen::SparseMatrix<double> A = H;
        for (int i = 0; i < A.rows(); ++i) {
            A.coeffRef(i, i) += lambda * (H.diagonal()(i) + 1e-6); 
        }

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(A);
        if(solver.info() != Eigen::Success) {
            std::cout << "Solver failed!" << std::endl;
            break;
        }
        
        Eigen::VectorXd delta_x = solver.solve(-g);

        // Evaluate the step 
        std::vector<Pose3> trial_nodes = nodes_;
        for (int i = 0; i < nodes_.size(); ++i) {
            trial_nodes[i].boxplus(delta_x.segment<6>(i * 6));
        }

        double new_error = calculateTotalError(trial_nodes);

        // 4. Accept or Reject
        if (new_error < initial_error) {
            nodes_ = trial_nodes;
            lambda /= 10.0; // decrease damping
            if (delta_x.norm() < 1e-6) break; // Convergence
        } else {
            lambda *= 10.0; // increase damping
        }
    }
}

const std::vector<Pose3>& FactorGraph::getNodes() { return nodes_; }
const std::vector<std::unique_ptr<Factor>>& FactorGraph::getFactors() { return factors_; }

void FactorGraph::setMaxWindowSize(size_t window_size) { max_window_size_ = window_size; }

void FactorGraph::prune() {
    if (nodes_.size() <= max_window_size_) return;

    // Identify how many nodes to remove (usually 1)
    int num_to_remove = nodes_.size() - max_window_size_;

    // Remove oldest nodes
    nodes_.erase(nodes_.begin(), nodes_.begin() + num_to_remove);

    // Update Factors: 
    // Remove factors connected to deleted nodes
    // Shift indices for remaining factors
    auto it = factors_.begin();
    while (it != factors_.end()) {
        bool connected_to_deleted = false;
        for (int& id : (*it)->getConnectedNodes()) {
            if (id < num_to_remove) {
                connected_to_deleted = true;
                break;
            }
            id -= num_to_remove; // Shift index left
        }

        if (connected_to_deleted) {
            it = factors_.erase(it);
        } else {
            ++it;
        }
    }
    
    // If we deleted the Prior, we must add a new one to Node 0
    // otherwise the graph becomes "floating" (singular Hessian).
    ensureAnchored();
}

void FactorGraph::buildLinearSystem(Eigen::SparseMatrix<double>& H, Eigen::VectorXd& g) {
    std::vector<Eigen::Triplet<double>> triplets;
    g.setZero();

    for (auto& f : factors_) {
        Eigen::VectorXd r = f->computeResidual(nodes_);
        Eigen::MatrixXd J = f->computeJacobian(nodes_);
        
        // Contribution: H = J^T * W * J , g = J^T * W * r
        Eigen::MatrixXd H_local = J.transpose() * f->getWeightMatrix() * J;
        Eigen::VectorXd g_local = J.transpose() * f->getWeightMatrix() * r;

        // Map local blocks to global indices
        // This loop handles Unary (1 node) or Binary (2 nodes) automatically
        for (size_t i = 0; i < f->getConnectedNodes().size(); ++i) {
            int id_i = f->getConnectedNodes()[i];
            
            // Update Global Gradient
            g.segment<6>(id_i * 6) += g_local.segment<6>(i * 6);

            for (size_t j = 0; j < f->getConnectedNodes().size(); ++j) {
                int id_j = f->getConnectedNodes()[j];
                
                // Update Global Hessian Blocks
                Eigen::Matrix<double, 6, 6> block = H_local.block<6,6>(i*6, j*6);
                for(int r=0; r<6; ++r) {
                    for(int c=0; c<6; ++c) {
                        triplets.push_back(Eigen::Triplet<double>(id_i*6+r, id_j*6+c, block(r,c)));
                    }
                }
            }
        }
    }
    H.setFromTriplets(triplets.begin(), triplets.end());
}

double FactorGraph::calculateTotalError(const std::vector<Pose3>& state_list) {
    double error = 0;
    for (auto& f : factors_) {
        Eigen::VectorXd r = f->computeResidual(state_list);
        error += 0.5 * r.transpose() * f->getWeightMatrix() * r;
    }
    return error;
}

double FactorGraph::calculateTotalError() { return calculateTotalError(this->nodes_); }

void FactorGraph::ensureAnchored() {
    bool has_prior = false;
    for(const auto& f : factors_) {
        if (dynamic_cast<PriorFactor*>(f.get()) && f->getConnectedNodes()[0] == 0) {
            has_prior = true; 
            break;
        }
    }
    if (!has_prior && !nodes_.empty()) {
        // Pin the new first node to its current optimized position
        Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
        addFactor(std::make_unique<PriorFactor>(0, nodes_[0], cov));
    }
}