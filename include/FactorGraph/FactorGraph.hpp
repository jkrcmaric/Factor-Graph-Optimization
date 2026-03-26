#include <vector>
#include <memory>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Sparse>
#include <eigen3/Eigen/Geometry>


class Pose3 {
public:
    // Constructors
    Pose3();
    Pose3(const Eigen::Matrix3d& R, const Eigen::Vector3d& t);

    // Accessors
    Eigen::Vector3d translation() const;
    Eigen::Matrix3d rotation() const;
    Eigen::Matrix4d matrix() const;

    // Boxplus: Pose = Exp(delta) * Pose
    // delta is a 6D vector [rho, phi] (translation nudge, rotation nudge)
    void boxplus(const Eigen::Vector<double, 6>& delta);

    // Boxminus: delta = Pose2.boxminus(Pose1)
    // Returns the 6D tangent vector that moves Pose1 to Pose2
    static Eigen::Vector<double, 6> boxminus(const Pose3& p2, const Pose3& p1);

private:
    // Internal representation 4x4 Transformation Matrix
    Eigen::Matrix4d T_;
};


// Base class for a Factor (Measurement/Constraint)
class Factor {
public:
    std::vector<int> connected_node_ids;

    virtual ~Factor() = default;

    void setWeightMatrix(Eigen::MatrixXd W);
    const Eigen::MatrixXd& getWeightMatrix() const;

    std::vector<int>& getConnectedNodes();
    
    virtual Eigen::VectorXd computeResidual(const std::vector<Pose3>& states) = 0;
    virtual Eigen::MatrixXd computeJacobian(const std::vector<Pose3>& states) = 0;

protected:
    Eigen::MatrixXd W_;
};


class PriorFactor : public Factor {
public:
    PriorFactor(int node_id, Pose3 fixed_pose, Eigen::Matrix<double, 6, 6> covariance);

    Eigen::VectorXd computeResidual(const std::vector<Pose3>& states) override;

    Eigen::MatrixXd computeJacobian(const std::vector<Pose3>& states) override;

private:
    Pose3 z_prior; // The "anchor" pose
};


class GNSSFactor : public Factor {
public:
    GNSSFactor(int node_id, const Eigen::Vector3d& position, const Eigen::Matrix3d& covariance);

    Eigen::VectorXd computeResidual(const std::vector<Pose3>& states) override;

    Eigen::MatrixXd computeJacobian(const std::vector<Pose3>& states) override;

private:
    Eigen::Vector3d z_gps_;
};


// The Factor Graph Optimizer
class FactorGraph {
public:
    void addNode(const Pose3& p);
    void addFactor(std::unique_ptr<Factor> f);

    void optimize(int max_iters = 10);

    const std::vector<Pose3>& getNodes();
    const std::vector<std::unique_ptr<Factor>>& getFactors();

    void setMaxWindowSize(size_t window_size);

    void prune();

private:
    std::vector<Pose3> nodes_;
    std::vector<std::unique_ptr<Factor>> factors_;
    size_t max_window_size_;

    void buildLinearSystem(Eigen::SparseMatrix<double>& H, Eigen::VectorXd& g);

    double calculateTotalError(const std::vector<Pose3>& state_list);
    
    double calculateTotalError();

    void ensureAnchored();
};