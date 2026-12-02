#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <limits>
#include <filesystem>
#include <sstream>
#include <map>

using namespace std;
namespace fs = std::filesystem;

// ============================================================
// C-Brain
// Plane strain, Q4 displacement FEM
// Two-branch finite viscoelastic Ogden model
// Budday-style implicit exponential integration
// Local Gauss-point incompressibility using Augmented Lagrangian
// Compression, tension and shear relaxation experiments
// ============================================================

// ------------------------- Model ----------------------------

const double width = 0.010;       // 0.01 = 10 mm
const double height = 0.005;      // 0.005 = 5 mm
const double thickness = 0.001;

const double elementSize = 0.001; // 0.001 = 1.0 mm

const int nx = static_cast<int>(round(width / elementSize));
const int ny = static_cast<int>(round(height / elementSize));

const double dx = width / nx;
const double dy = height / ny;

const int nNodes = (nx + 1) * (ny + 1);
const int nElements = nx * ny;
const int nGauss = 4;

const int nDispDOF = 2 * nNodes;
// One additional global unknown is used as the Lagrange multiplier that
// enforces zero mean horizontal displacement along the bottom edge.
const int bottomUxMultiplierDOF = nDispDOF;
const int nDOF = nDispDOF + 1;

const int nTotalGauss = nElements * nGauss;

// ------------------------- Material -------------------------

const double muInfinity = 360.0;
const double mu1 = 1780.0;
const double mu2 = 820.0;

const double eta1 = 10180.0;
const double eta2 = 697880.0;

const double alphaOgden = -16.07;

const double instantaneousShear =
    muInfinity + mu1 + mu2;

// Augmented Lagrangian penalty parameter.
// Increase cautiously if the local J error remains too large.
const double bulkPenalty =
    100.0 * instantaneousShear;

// Local incompressibility tolerance at every Gauss point.
const double localJTolerance = 1.0e-6;

const int maxAugmentedIterations = 50;

// ------------------------- Loading --------------------------

enum class LoadingMode {
    Compression,
    Tension,
    Shear
};

const double compressionStretch = 0.90;
const double tensionStretch = 1.10;

const double loadingRampTime = 1.0;
const double holdTime = 300.0;

// Independent time-step settings for the loading phase of each experiment.
// Compression: 1.0 s loading with 0.5 s increments (2 loading steps).
// Tension and shear can be adjusted independently below.
const double compressionLoadingDt = 0.5;
const double tensionLoadingDt = 0.5;
const double shearLoadingDt = 0.5;
const double shearLoadingRampTime = 2.0;

// Time increment during the relaxation/holding phase for all experiments.
const double relaxationDt = 0.5;

// The active increment is selected separately at every time step and is also
// used by the implicit exponential viscoelastic corrector.
double activeTimeStep = relaxationDt;

// Select which relaxation experiments will be executed.
// This version runs compression and tension; shear is disabled by default.
// Set an option to true/false to enable/skip that experiment.
const bool RUN_COMPRESSION_RELAXATION = true;
const bool RUN_TENSION_RELAXATION     = true;
const bool RUN_SHEAR_RELAXATION       = true;


// ------------------------- Solver ---------------------------

const int maxNewtonIterations = 30;
const int maxLineSearch = 10;

const double newtonTolerance = 1.0e-8;

const double originalArea = width * thickness;

const double referenceLoad =
    max(1.0e-8, instantaneousShear * originalArea);

// ------------------------- Structures -----------------------

struct Matrix3 {
    double a[3][3] = {};
};

struct EigenSystem {
    double values[3] = {};
    Matrix3 vectors;
};

struct ViscoBranch {
    double mu = 0.0;
    double eta = 1.0;
    Matrix3 invCv;
};

struct GaussState {
    ViscoBranch branch1;
    ViscoBranch branch2;
};

struct ShapeData {
    double N[4] = {};
    double dNdx[4] = {};
    double dNdy[4] = {};

    double detJ = 0.0;
    double weight = 0.0;
};

struct MaterialResult {
    Matrix3 F;
    Matrix3 tau;
    Matrix3 P;

    double J = 0.0;
    double pressure = 0.0;
};

struct JStatistics {
    double minJ = numeric_limits<double>::max();
    double maxJ = -numeric_limits<double>::max();
    double maxError = 0.0;

    double averageJ = 0.0;
    double volumeRatio = 0.0;
};

using Vector = vector<double>;
using Matrix = vector<vector<double>>;
using SparseMatrix = vector<map<int, double>>;

// ---------------------- Matrix operations -------------------

Matrix3 identityMatrix() {
    Matrix3 I;

    for (int i = 0; i < 3; ++i)
        I.a[i][i] = 1.0;

    return I;
}

Matrix3 transpose(const Matrix3& A) {
    Matrix3 B;

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            B.a[i][j] = A.a[j][i];

    return B;
}

Matrix3 multiply(const Matrix3& A, const Matrix3& B) {
    Matrix3 C;

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                C.a[i][j] += A.a[i][k] * B.a[k][j];

    return C;
}

Matrix3 add(const Matrix3& A, const Matrix3& B) {
    Matrix3 C;

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C.a[i][j] = A.a[i][j] + B.a[i][j];

    return C;
}

Matrix3 subtract(const Matrix3& A, const Matrix3& B) {
    Matrix3 C;

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C.a[i][j] = A.a[i][j] - B.a[i][j];

    return C;
}

Matrix3 scaleMatrix(const Matrix3& A, double s) {
    Matrix3 B;

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            B.a[i][j] = s * A.a[i][j];

    return B;
}

double determinant(const Matrix3& A) {
    return
        A.a[0][0] *
        (A.a[1][1] * A.a[2][2] -
         A.a[1][2] * A.a[2][1])

        - A.a[0][1] *
        (A.a[1][0] * A.a[2][2] -
         A.a[1][2] * A.a[2][0])

        + A.a[0][2] *
        (A.a[1][0] * A.a[2][1] -
         A.a[1][1] * A.a[2][0]);
}

bool inverse(const Matrix3& A, Matrix3& B) {
    double d = determinant(A);

    if (!isfinite(d) || abs(d) < 1.0e-14)
        return false;

    B.a[0][0] =
        (A.a[1][1] * A.a[2][2] -
         A.a[1][2] * A.a[2][1]) / d;

    B.a[0][1] =
        -(A.a[0][1] * A.a[2][2] -
          A.a[0][2] * A.a[2][1]) / d;

    B.a[0][2] =
        (A.a[0][1] * A.a[1][2] -
         A.a[0][2] * A.a[1][1]) / d;

    B.a[1][0] =
        -(A.a[1][0] * A.a[2][2] -
          A.a[1][2] * A.a[2][0]) / d;

    B.a[1][1] =
        (A.a[0][0] * A.a[2][2] -
         A.a[0][2] * A.a[2][0]) / d;

    B.a[1][2] =
        -(A.a[0][0] * A.a[1][2] -
          A.a[0][2] * A.a[1][0]) / d;

    B.a[2][0] =
        (A.a[1][0] * A.a[2][1] -
         A.a[1][1] * A.a[2][0]) / d;

    B.a[2][1] =
        -(A.a[0][0] * A.a[2][1] -
          A.a[0][1] * A.a[2][0]) / d;

    B.a[2][2] =
        (A.a[0][0] * A.a[1][1] -
         A.a[0][1] * A.a[1][0]) / d;

    return true;
}

bool enforceIsochoricFv(Matrix3& Fv) {
    double Jv = determinant(Fv);

    if (!isfinite(Jv) || Jv <= 0.0)
        return false;

    Fv = scaleMatrix(Fv, pow(Jv, -1.0 / 3.0));

    return true;
}

// ---------------------- Eigen solver ------------------------

EigenSystem jacobiEigenSolver(const Matrix3& A) {
    Matrix3 D = A;
    Matrix3 Q = identityMatrix();

    for (int it = 0; it < 100; ++it) {

        int p = 0;
        int q = 1;

        double m = abs(D.a[0][1]);

        if (abs(D.a[0][2]) > m) {
            p = 0;
            q = 2;
            m = abs(D.a[0][2]);
        }

        if (abs(D.a[1][2]) > m) {
            p = 1;
            q = 2;
            m = abs(D.a[1][2]);
        }

        if (m < 1.0e-12)
            break;

        double app = D.a[p][p];
        double aqq = D.a[q][q];
        double apq = D.a[p][q];

        double tau = (aqq - app) / (2.0 * apq);

        double t =
            (tau >= 0.0)
            ? 1.0 / (tau + sqrt(1.0 + tau * tau))
            : -1.0 / (-tau + sqrt(1.0 + tau * tau));

        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;

        D.a[p][p] = app - t * apq;
        D.a[q][q] = aqq + t * apq;

        D.a[p][q] = 0.0;
        D.a[q][p] = 0.0;

        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q)
                continue;

            double akp = D.a[k][p];
            double akq = D.a[k][q];

            D.a[k][p] = D.a[p][k] =
                c * akp - s * akq;

            D.a[k][q] = D.a[q][k] =
                s * akp + c * akq;
        }

        for (int k = 0; k < 3; ++k) {
            double qkp = Q.a[k][p];
            double qkq = Q.a[k][q];

            Q.a[k][p] = c * qkp - s * qkq;
            Q.a[k][q] = s * qkp + c * qkq;
        }
    }

    EigenSystem e;

    for (int i = 0; i < 3; ++i)
        e.values[i] = D.a[i][i];

    e.vectors = Q;

    return e;
}

// ---------------------- Ogden material ----------------------

Matrix3 calculateOgdenStress(
    const Matrix3& B,
    double mu,
    double alpha)
{
    double detB = determinant(B);

    if (detB <= 0.0 ||
        mu <= 0.0 ||
        abs(alpha) < 1.0e-12)
    {
        throw runtime_error(
            "Invalid tensor in Ogden stress calculation."
        );
    }

    double Je = sqrt(detB);

    Matrix3 Biso =
        scaleMatrix(B, pow(Je, -2.0 / 3.0));

    EigenSystem eig = jacobiEigenSolver(Biso);

    double lambda[3];

    for (int i = 0; i < 3; ++i) {

        if (eig.values[i] <= 0.0)
            throw runtime_error(
                "Non-positive Ogden eigenvalue."
            );

        lambda[i] = sqrt(eig.values[i]);
    }

    Matrix3 principal;

    for (int i = 0; i < 3; ++i) {

        double other = 0.0;

        for (int j = 0; j < 3; ++j)
            if (j != i)
                other += pow(lambda[j], alpha);

        principal.a[i][i] =
            (2.0 * mu / alpha) *
            (
                (2.0 / 3.0) * pow(lambda[i], alpha)
                -
                (1.0 / 3.0) * other
            );
    }

    return multiply(
        multiply(eig.vectors, principal),
        transpose(eig.vectors)
    );
}

// ---------------- Implicit exponential viscoelastic update ----------------

// Ogden principal Kirchhoff stresses as functions of logarithmic elastic
// principal stretches. The isochoric projection is retained because the
// augmented-Lagrangian formulation permits a small local J error.
void ogdenPrincipalStressFromLogStretch(
    const double q[3],
    double mu,
    double alpha,
    double stress[3])
{
    const double meanQ = (q[0] + q[1] + q[2]) / 3.0;
    double lambdaBar[3];

    for (int a = 0; a < 3; ++a)
        lambdaBar[a] = exp(q[a] - meanQ);

    for (int a = 0; a < 3; ++a) {
        double other = 0.0;
        for (int b = 0; b < 3; ++b) {
            if (b != a)
                other += pow(lambdaBar[b], alpha);
        }

        stress[a] = (2.0 * mu / alpha) *
            ((2.0 / 3.0) * pow(lambdaBar[a], alpha)
             - (1.0 / 3.0) * other);
    }
}

// Consistent analytical Jacobian of the local exponential corrector:
// K_ab = dR_a/dq_b = delta_ab + dt/(2 eta) * ds_a/dq_b.
// This is the exact derivative of the implemented isochoric Ogden
// principal-stress expression with respect to logarithmic stretches q.
void exponentialCorrectorTangentAnalytical(
    const double q[3],
    double dtStep,
    double mu,
    double eta,
    double alpha,
    double K[3][3])
{
    const double meanQ = (q[0] + q[1] + q[2]) / 3.0;
    double x[3];

    for (int a = 0; a < 3; ++a)
        x[a] = exp(alpha * (q[a] - meanQ));

    const double factor = dtStep / (2.0 * eta);

    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            double ds = (2.0 * mu / alpha) *
                ((2.0 / 3.0) * alpha * x[a] *
                    ((a == b ? 1.0 : 0.0) - 1.0 / 3.0));

            for (int c = 0; c < 3; ++c) {
                if (c == a) continue;
                ds -= (2.0 * mu / alpha) * (1.0 / 3.0) *
                    alpha * x[c] *
                    ((c == b ? 1.0 : 0.0) - 1.0 / 3.0);
            }

            K[a][b] = (a == b ? 1.0 : 0.0) + factor * ds;
        }
    }
}

// Independent central-difference verification of the analytical local tangent.
double validateExponentialCorrectorTangent()
{
    const double testStates[][3] = {
        {0.00, 0.00, 0.00},
        {0.08, -0.03, -0.05},
        {-0.12, 0.04, 0.08},
        {0.20, -0.10, -0.10},
        {-0.18, 0.09, 0.09},
        {0.015, -0.025, 0.010}
    };
    const double h = 1.0e-6;
    double maxRelativeError = 0.0;
    double maxAbsoluteError = 0.0;

    for (const auto& state : testStates) {
        for (const auto parameters : {
            array<double,3>{mu1, eta1, 0.5},
            array<double,3>{mu2, eta2, 1.0},
            array<double,3>{mu1, eta1, 1.0}
        }) {
            const double mu = parameters[0];
            const double eta = parameters[1];
            const double dt = parameters[2];
            double analytical[3][3] = {};
            exponentialCorrectorTangentAnalytical(
                state, dt, mu, eta, alphaOgden, analytical
            );

            for (int b = 0; b < 3; ++b) {
                double qp[3] = {state[0], state[1], state[2]};
                double qm[3] = {state[0], state[1], state[2]};
                qp[b] += h;
                qm[b] -= h;

                double sp[3], sm[3];
                ogdenPrincipalStressFromLogStretch(
                    qp, mu, alphaOgden, sp
                );
                ogdenPrincipalStressFromLogStretch(
                    qm, mu, alphaOgden, sm
                );

                for (int a = 0; a < 3; ++a) {
                    const double numerical =
                        ( (a == b ? 1.0 : 0.0) +
                          dt / (2.0 * eta) *
                          (sp[a] - sm[a]) / (2.0 * h) );
                    const double error = abs(analytical[a][b] - numerical);
                    maxAbsoluteError = max(maxAbsoluteError, error);
                    maxRelativeError = max(
                        maxRelativeError,
                        error / max(1.0, abs(numerical))
                    );
                }
            }
        }
    }

    cout << "Local analytical tangent validation: max abs error = "
         << scientific << maxAbsoluteError
         << ", max scaled relative error = " << maxRelativeError
         << defaultfloat << "\n";

    if (!isfinite(maxRelativeError) || maxRelativeError > 1.0e-8)
        throw runtime_error("Analytical local tangent validation failed.");

    return maxRelativeError;
}

void exponentialCorrectorResidual(
    const double q[3],
    const double qTrial[3],
    double dtStep,
    double mu,
    double eta,
    double alpha,
    double R[3])
{
    double stress[3];
    ogdenPrincipalStressFromLogStretch(
        q, mu, alpha, stress
    );

    for (int a = 0; a < 3; ++a) {
        R[a] = q[a] - qTrial[a]
             + (dtStep / (2.0 * eta)) * stress[a];
    }
}

bool solveThreeByThree(
    double A[3][3],
    const double rhs[3],
    double solution[3])
{
    double M[3][4] = {};

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            M[i][j] = A[i][j];
        M[i][3] = rhs[i];
    }

    for (int k = 0; k < 3; ++k) {
        int pivot = k;
        for (int i = k + 1; i < 3; ++i) {
            if (abs(M[i][k]) > abs(M[pivot][k]))
                pivot = i;
        }

        if (!isfinite(M[pivot][k]) || abs(M[pivot][k]) < 1.0e-14)
            return false;

        if (pivot != k) {
            for (int j = k; j < 4; ++j)
                swap(M[k][j], M[pivot][j]);
        }

        const double diagonal = M[k][k];
        for (int j = k; j < 4; ++j)
            M[k][j] /= diagonal;

        for (int i = 0; i < 3; ++i) {
            if (i == k)
                continue;
            const double factor = M[i][k];
            for (int j = k; j < 4; ++j)
                M[i][j] -= factor * M[k][j];
        }
    }

    for (int i = 0; i < 3; ++i) {
        solution[i] = M[i][3];
        if (!isfinite(solution[i]))
            return false;
    }
    return true;
}

bool updateBranchImplicitExponential(
    const Matrix3& F,
    ViscoBranch& branch,
    double dtStep,
    int* correctorIterations = nullptr)
{
    if (correctorIterations)
        *correctorIterations = 0;

    // Elastic predictor:
    // [b_e]^tr = F * (Cv_n)^(-1) * F^T.
    Matrix3 bTrial = multiply(
        multiply(F, branch.invCv),
        transpose(F)
    );

    // Remove round-off asymmetry before the symmetric eigensolve.
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            const double v = 0.5 * (bTrial.a[i][j] + bTrial.a[j][i]);
            bTrial.a[i][j] = v;
            bTrial.a[j][i] = v;
        }
    }

    EigenSystem eig = jacobiEigenSolver(bTrial);

    double qTrial[3];
    double q[3];

    for (int a = 0; a < 3; ++a) {
        if (!isfinite(eig.values[a]) || eig.values[a] <= 1.0e-14)
            return false;

        const double lambdaTrial = sqrt(eig.values[a]);
        qTrial[a] = log(lambdaTrial);
        q[a] = qTrial[a];
    }

    // Implicit exponential corrector:
    // q_a - q_a^tr + dt/(2 eta) * s_a(q) = 0.
    constexpr int maxCorrectorIterations = 30;
    constexpr double correctorTolerance = 1.0e-10;

    bool converged = false;

    for (int it = 0; it < maxCorrectorIterations; ++it) {
        double R[3];
        exponentialCorrectorResidual(
            q, qTrial, dtStep, branch.mu, branch.eta,
            alphaOgden, R
        );

        double normR = 0.0;
        for (double value : R)
            normR = max(normR, abs(value));

        if (correctorIterations)
            *correctorIterations = it;

        if (!isfinite(normR))
            return false;

        if (normR < correctorTolerance) {
            converged = true;
            break;
        }

        // Exact analytical tangent of the local implicit corrector.
        double K[3][3] = {};
        exponentialCorrectorTangentAnalytical(
            q, dtStep, branch.mu, branch.eta, alphaOgden, K
        );

        double rhs[3] = {-R[0], -R[1], -R[2]};
        double dq[3];

        if (!solveThreeByThree(K, rhs, dq))
            return false;

        // Damped Newton corrector for robustness.
        bool accepted = false;
        double factor = 1.0;

        for (int ls = 0; ls < 12; ++ls) {
            double candidate[3] = {
                q[0] + factor * dq[0],
                q[1] + factor * dq[1],
                q[2] + factor * dq[2]
            };

            double Rc[3];
            exponentialCorrectorResidual(
                candidate, qTrial, dtStep, branch.mu, branch.eta,
                alphaOgden, Rc
            );

            double candidateNorm = 0.0;
            for (double value : Rc)
                candidateNorm = max(candidateNorm, abs(value));

            if (isfinite(candidateNorm) && candidateNorm < normR) {
                for (int a = 0; a < 3; ++a)
                    q[a] = candidate[a];
                accepted = true;
                break;
            }

            factor *= 0.5;
        }

        if (!accepted)
            return false;
    }

    if (!converged) {
        double R[3];
        exponentialCorrectorResidual(
            q, qTrial, dtStep, branch.mu, branch.eta,
            alphaOgden, R
        );
        double normR = 0.0;
        for (double value : R)
            normR = max(normR, abs(value));
        converged = normR < correctorTolerance;
    }

    if (!converged)
        return false;

    // Reconstruct corrected elastic left Cauchy-Green tensor
    // using the trial principal directions and corrected stretches.
    Matrix3 bElastic;
    for (int a = 0; a < 3; ++a) {
        const double lambdaSquared = exp(2.0 * q[a]);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                bElastic.a[i][j] +=
                    lambdaSquared *
                    eig.vectors.a[i][a] *
                    eig.vectors.a[j][a];
            }
        }
    }

    Matrix3 invF;
    if (!inverse(F, invF))
        return false;

    // At the end of the corrector:
    // (Cv)^(-1) = F^(-1) * b_e * F^(-T).
    Matrix3 invCvNew = multiply(
        multiply(invF, bElastic),
        transpose(invF)
    );

    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            const double v = 0.5 * (invCvNew.a[i][j] + invCvNew.a[j][i]);
            invCvNew.a[i][j] = v;
            invCvNew.a[j][i] = v;
        }
    }

    const double detInvCv = determinant(invCvNew);
    if (!isfinite(detInvCv) || detInvCv <= 0.0)
        return false;

    // Numerical projection onto the isochoric internal-variable manifold.
    invCvNew = scaleMatrix(
        invCvNew, pow(detInvCv, -1.0 / 3.0)
    );

    branch.invCv = invCvNew;

    if (correctorIterations)
        *correctorIterations += 1;

    return true;
}

Matrix3 calculateBranchStress(
    const Matrix3& F,
    const ViscoBranch& branch)
{
    Matrix3 be = multiply(
        multiply(F, branch.invCv),
        transpose(F)
    );

    return calculateOgdenStress(
        be, branch.mu, alphaOgden
    );
}


// ---------------------- Q4 interpolation --------------------

void shapeFunctions(
    double xi,
    double eta,
    double N[4],
    double dN_dxi[4],
    double dN_deta[4])
{
    N[0] = 0.25 * (1-xi) * (1-eta);
    N[1] = 0.25 * (1+xi) * (1-eta);
    N[2] = 0.25 * (1+xi) * (1+eta);
    N[3] = 0.25 * (1-xi) * (1+eta);

    dN_dxi[0] = -0.25 * (1-eta);
    dN_dxi[1] =  0.25 * (1-eta);
    dN_dxi[2] =  0.25 * (1+eta);
    dN_dxi[3] = -0.25 * (1+eta);

    dN_deta[0] = -0.25 * (1-xi);
    dN_deta[1] = -0.25 * (1+xi);
    dN_deta[2] =  0.25 * (1+xi);
    dN_deta[3] =  0.25 * (1-xi);
}

ShapeData makeShapeData(
    double xi,
    double eta,
    const vector<array<double,2>>& nodes,
    const vector<int>& conn,
    double gw = 1.0)
{
    ShapeData s;

    double dxi[4], deta[4];

    shapeFunctions(
        xi, eta,
        s.N,
        dxi,
        deta
    );

    double x_xi = 0.0;
    double x_eta = 0.0;
    double y_xi = 0.0;
    double y_eta = 0.0;

    for (int a = 0; a < 4; ++a) {

        int n = conn[a];

        x_xi += dxi[a] * nodes[n][0];
        x_eta += deta[a] * nodes[n][0];

        y_xi += dxi[a] * nodes[n][1];
        y_eta += deta[a] * nodes[n][1];
    }

    s.detJ =
        x_xi * y_eta -
        x_eta * y_xi;

    if (!isfinite(s.detJ) || s.detJ <= 1.0e-14)
        throw runtime_error(
            "Invalid geometric Jacobian. Check Q4 node ordering."
        );

    for (int a = 0; a < 4; ++a) {

        s.dNdx[a] =
            (y_eta * dxi[a] -
             y_xi * deta[a]) / s.detJ;

        s.dNdy[a] =
            (-x_eta * dxi[a] +
              x_xi * deta[a]) / s.detJ;
    }

    s.weight =
        s.detJ * gw * thickness;

    return s;
}

const double gauss = 1.0 / sqrt(3.0);

const double gpXi[4] = {
    -gauss, gauss, gauss, -gauss
};

const double gpEta[4] = {
    -gauss, -gauss, gauss, gauss
};

const double gpWeight[4] = {
    1.0, 1.0, 1.0, 1.0
};

Matrix3 deformationGradient(
    const Vector& x,
    const vector<int>& conn,
    const ShapeData& s)
{
    Matrix3 F = identityMatrix();

    for (int a = 0; a < 4; ++a) {

        int n = conn[a];

        double ux = x[2*n];
        double uy = x[2*n+1];

        F.a[0][0] += ux * s.dNdx[a];
        F.a[0][1] += ux * s.dNdy[a];

        F.a[1][0] += uy * s.dNdx[a];
        F.a[1][1] += uy * s.dNdy[a];
    }

    // Plane strain: F33 = 1.
    return F;
}

// ---------------------- Mesh generation ---------------------

void generateMesh(
    vector<array<double,2>>& nodes,
    vector<array<int,4>>& elements)
{
    nodes.resize(nNodes);

    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {

            nodes[j*(nx+1)+i] = {
                i * dx,
                j * dy
            };
        }
    }

    elements.resize(nElements);

    int e = 0;

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {

            int n1 = j*(nx+1)+i;
            int n2 = n1+1;
            int n4 = n1+nx+1;
            int n3 = n4+1;

            elements[e++] = {
                n1, n2, n3, n4
            };
        }
    }
}

double calculateReferenceVolume(
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements)
{
    double v = 0.0;

    for (const auto& el : elements) {

        vector<int> conn(el.begin(), el.end());

        for (int g = 0; g < nGauss; ++g) {

            ShapeData s = makeShapeData(
                gpXi[g],
                gpEta[g],
                nodes,
                conn,
                gpWeight[g]
            );

            v += s.weight;
        }
    }

    if (!isfinite(v) || v <= 0.0)
        throw runtime_error("Invalid reference volume.");

    return v;
}

// ---------------------- Deviatoric stress -------------------

Matrix3 calculateTotalDeviatoricStress(
    const Matrix3& F,
    const GaussState& committed,
    bool updateTrial)
{
    Matrix3 B =
        multiply(F, transpose(F));

    Matrix3 tauEq =
        calculateOgdenStress(
            B,
            muInfinity,
            alphaOgden
        );

    ViscoBranch b1 = committed.branch1;
    ViscoBranch b2 = committed.branch2;

    if (updateTrial) {

        if (!updateBranchImplicitExponential(F, b1, activeTimeStep) ||
            !updateBranchImplicitExponential(F, b2, activeTimeStep))
        {
            throw runtime_error(
                "Implicit exponential viscoelastic corrector failed."
            );
        }
    }

    Matrix3 tau1 =
        calculateBranchStress(F, b1);

    Matrix3 tau2 =
        calculateBranchStress(F, b2);

    return add(
        add(tauEq, tau1),
        tau2
    );
}

// ---------------- Consistent algorithmic material tangent ----------------
// The tangent is obtained by differentiating the spectral material update.
// For each branch, the implicit corrector is differentiated by the implicit
// function theorem: dq/dqTrial = (dR/dq)^(-1). The spectral derivative then
// includes both eigenvalue and eigenprojector contributions.

void ogdenPrincipalStressAndTangent(
    const double q[3], double mu, double alpha,
    double stress[3], double ds_dq[3][3])
{
    const double meanQ = (q[0] + q[1] + q[2]) / 3.0;
    double x[3];
    for (int a = 0; a < 3; ++a)
        x[a] = exp(alpha * (q[a] - meanQ));

    for (int a = 0; a < 3; ++a) {
        double other = 0.0;
        for (int c = 0; c < 3; ++c)
            if (c != a) other += x[c];
        stress[a] = (2.0 * mu / alpha) *
            ((2.0 / 3.0) * x[a] - (1.0 / 3.0) * other);
    }

    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            double value = (2.0 / 3.0) * x[a] *
                ((a == b ? 1.0 : 0.0) - 1.0 / 3.0);
            for (int c = 0; c < 3; ++c) {
                if (c == a) continue;
                value -= (1.0 / 3.0) * x[c] *
                    ((c == b ? 1.0 : 0.0) - 1.0 / 3.0);
            }
            ds_dq[a][b] = 2.0 * mu * value;
        }
    }
}

bool invert3x3(const double A[3][3], double invA[3][3])
{
    for (int j = 0; j < 3; ++j) {
        double rhs[3] = {0.0, 0.0, 0.0};
        double sol[3] = {};
        rhs[j] = 1.0;
        double copy[3][3];
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) copy[i][k] = A[i][k];
        if (!solveThreeByThree(copy, rhs, sol)) return false;
        for (int i = 0; i < 3; ++i) invA[i][j] = sol[i];
    }
    return true;
}

bool correctedPrincipalResponse(
    const double beta[3], double dtStep, double mu, double eta,
    bool visco, double stress[3], double dStress_dBeta[3][3])
{
    double qTrial[3], q[3];
    for (int i = 0; i < 3; ++i) {
        if (!isfinite(beta[i]) || beta[i] <= 1.0e-14) return false;
        qTrial[i] = 0.5 * log(beta[i]);
        q[i] = qTrial[i];
    }

    if (visco) {
        bool converged = false;
        for (int it = 0; it < 30; ++it) {
            double sig[3], ds[3][3], R[3];
            ogdenPrincipalStressAndTangent(q, mu, alphaOgden, sig, ds);
            double normR = 0.0;
            for (int a = 0; a < 3; ++a) {
                R[a] = q[a] - qTrial[a] +
                    dtStep / (2.0 * eta) * sig[a];
                normR = max(normR, abs(R[a]));
            }
            if (normR < 1.0e-10) { converged = true; break; }
            double K[3][3], rhs[3], dq[3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    K[a][b] = (a == b ? 1.0 : 0.0) +
                        dtStep / (2.0 * eta) * ds[a][b];
            for (int a = 0; a < 3; ++a) rhs[a] = -R[a];
            if (!solveThreeByThree(K, rhs, dq)) return false;
            bool accepted = false;
            double factor = 1.0;
            for (int ls = 0; ls < 12; ++ls) {
                double qc[3], sc[3];
                for (int a = 0; a < 3; ++a) qc[a] = q[a] + factor*dq[a];
                ogdenPrincipalStressFromLogStretch(qc, mu, alphaOgden, sc);
                double nc = 0.0;
                for (int a = 0; a < 3; ++a)
                    nc = max(nc, abs(qc[a] - qTrial[a] +
                        dtStep/(2.0*eta)*sc[a]));
                if (isfinite(nc) && nc < normR) {
                    for (int a = 0; a < 3; ++a) q[a] = qc[a];
                    accepted = true; break;
                }
                factor *= 0.5;
            }
            if (!accepted) return false;
        }
        if (!converged) {
            double sig[3];
            ogdenPrincipalStressFromLogStretch(q, mu, alphaOgden, sig);
            double nr = 0.0;
            for (int a = 0; a < 3; ++a)
                nr = max(nr, abs(q[a]-qTrial[a]+dtStep/(2.0*eta)*sig[a]));
            converged = nr < 1.0e-10;
        }
        if (!converged) return false;
    }

    double ds_dq[3][3];
    ogdenPrincipalStressAndTangent(q, mu, alphaOgden, stress, ds_dq);

    double M[3][3];
    if (visco) {
        double K[3][3], invK[3][3];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                K[a][b] = (a == b ? 1.0 : 0.0) +
                    dtStep/(2.0*eta)*ds_dq[a][b];
        if (!invert3x3(K, invK)) return false;
        // M = ds/dq * dq/dqTrial = ds/dq * inv(K).
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                M[a][b] = 0.0;
                for (int c = 0; c < 3; ++c)
                    M[a][b] += ds_dq[a][c] * invK[c][b];
            }
    } else {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) M[a][b] = ds_dq[a][b];
    }

    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            dStress_dBeta[a][b] = M[a][b] / (2.0 * beta[b]);
    return true;
}

Matrix3 applySpectralTangent(
    const EigenSystem& eig, const double stress[3],
    const double D[3][3], const Matrix3& dB)
{
    Matrix3 local = multiply(
        multiply(transpose(eig.vectors), dB), eig.vectors);
    Matrix3 dLocal;

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            if (i == j) {
                for (int k = 0; k < 3; ++k)
                    dLocal.a[i][i] += D[i][k] * local.a[k][k];
            } else {
                const double bi = eig.values[i], bj = eig.values[j];
                const double scale = max({1.0, abs(bi), abs(bj)});
                double coefficient;
                if (abs(bi-bj) > 1.0e-8*scale) {
                    coefficient = (stress[i]-stress[j])/(bi-bj);
                } else {
                    coefficient = 0.5 *
                        ((D[i][i]-D[i][j]) + (D[j][j]-D[j][i]));
                }
                dLocal.a[i][j] = coefficient * local.a[i][j];
            }
        }
    return multiply(multiply(eig.vectors, dLocal), transpose(eig.vectors));
}

bool spectralStressAndTangent(
    const Matrix3& B, double mu, double eta, bool visco,
    double dtStep, Matrix3& tau, Matrix3 dTau_dB[3][3])
{
    EigenSystem eig = jacobiEigenSolver(B);
    double stress[3], D[3][3];
    if (!correctedPrincipalResponse(
            eig.values, dtStep, mu, eta, visco, stress, D)) return false;
    Matrix3 principal;
    for (int i = 0; i < 3; ++i) principal.a[i][i] = stress[i];
    tau = multiply(multiply(eig.vectors, principal), transpose(eig.vectors));

    for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l) {
            Matrix3 basis;
            basis.a[k][l] = 1.0;
            dTau_dB[k][l] = applySpectralTangent(eig, stress, D, basis);
        }
    return true;
}


struct MaterialTangentResult {
    Matrix3 tau;
    Matrix3 P;
    double A[3][3][3][3] = {};
};

Matrix3 contractSpectralTangent(
    Matrix3 dTau_dB[3][3], const Matrix3& dB)
{
    Matrix3 result;
    for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l)
            result = add(result, scaleMatrix(dTau_dB[k][l], dB.a[k][l]));
    return result;
}

bool evaluateMaterialWithTangent(
    const Matrix3& F, double pressure, const GaussState& committed,
    MaterialTangentResult& out)
{
    const double J = determinant(F);
    if (!isfinite(J) || J <= 0.0) return false;
    Matrix3 invF;
    if (!inverse(F, invF)) return false;

    Matrix3 B0 = multiply(F, transpose(F));
    Matrix3 B1 = multiply(multiply(F, committed.branch1.invCv), transpose(F));
    Matrix3 B2 = multiply(multiply(F, committed.branch2.invCv), transpose(F));

    Matrix3 tau0, d0[3][3], tau1, d1[3][3], tau2, d2[3][3];
    if (!spectralStressAndTangent(B0, muInfinity, 1.0, false,
                                  activeTimeStep, tau0, d0)) return false;
    if (!spectralStressAndTangent(B1, committed.branch1.mu,
                                  committed.branch1.eta, true,
                                  activeTimeStep, tau1, d1)) return false;
    if (!spectralStressAndTangent(B2, committed.branch2.mu,
                                  committed.branch2.eta, true,
                                  activeTimeStep, tau2, d2)) return false;

    Matrix3 tauDev = add(add(tau0, tau1), tau2);
    out.tau = add(tauDev,
        scaleMatrix(identityMatrix(), J * pressure));
    Matrix3 invFT = transpose(invF);
    out.P = multiply(out.tau, invFT);

    for (int k = 0; k < 2; ++k) {
        for (int l = 0; l < 2; ++l) {
            Matrix3 dF;
            dF.a[k][l] = 1.0;

            Matrix3 dB0 = add(multiply(dF, transpose(F)),
                              multiply(F, transpose(dF)));
            Matrix3 dB1 = add(
                multiply(multiply(dF, committed.branch1.invCv), transpose(F)),
                multiply(multiply(F, committed.branch1.invCv), transpose(dF)));
            Matrix3 dB2 = add(
                multiply(multiply(dF, committed.branch2.invCv), transpose(F)),
                multiply(multiply(F, committed.branch2.invCv), transpose(dF)));

            Matrix3 dTau = add(
                add(contractSpectralTangent(d0, dB0),
                    contractSpectralTangent(d1, dB1)),
                contractSpectralTangent(d2, dB2));

            // p = multiplier + bulkPenalty*(J-1), so d(J*p)/dF
            // contributes (p + J*bulkPenalty) * dJ * I.
            const double dJ = J * invF.a[l][k];
            dTau = add(dTau, scaleMatrix(
                identityMatrix(), (pressure + J*bulkPenalty)*dJ));

            // d(F^{-T}) = -F^{-T} * dF^T * F^{-T}.
            Matrix3 dInvFT = scaleMatrix(
                multiply(multiply(invFT, transpose(dF)), invFT), -1.0);
            Matrix3 dP = add(
                multiply(dTau, invFT),
                multiply(out.tau, dInvFT));

            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    out.A[i][j][k][l] = dP.a[i][j];
        }
    }
    return true;
}

// ---------------------- Augmented Lagrangian pressure -------

double effectivePressure(
    double multiplier,
    double J)
{
    return multiplier + bulkPenalty * (J - 1.0);
}

MaterialResult evaluateMaterial(
    const Matrix3& F,
    double pressure,
    const GaussState& committed,
    bool updateTrial)
{
    MaterialResult out;

    out.F = F;
    out.J = determinant(F);
    out.pressure = pressure;

    if (!isfinite(out.J) || out.J <= 0.0)
        throw runtime_error(
            "Invalid or non-positive deformation Jacobian."
        );

    Matrix3 tauDev =
        calculateTotalDeviatoricStress(
            F,
            committed,
            updateTrial
        );

    // Volumetric Kirchhoff stress:
    // tau_vol = J * p * I
    Matrix3 tauVol =
        scaleMatrix(
            identityMatrix(),
            out.J * pressure
        );

    out.tau = add(tauDev, tauVol);

    Matrix3 invF;

    if (!inverse(F, invF))
        throw runtime_error(
            "Singular deformation gradient."
        );

    // First Piola-Kirchhoff stress:
    // P = tau * F^{-T}
    out.P =
        multiply(
            out.tau,
            transpose(invF)
        );

    return out;
}

// ---------------------- Residual assembly -------------------

Vector assembleResidual(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    const Vector& pressureMultiplier)
{
    Vector R(nDOF, 0.0);

    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        for (int g = 0; g < nGauss; ++g) {

            int gpIndex = el*nGauss+g;

            ShapeData s = makeShapeData(
                gpXi[g],
                gpEta[g],
                nodes,
                conn,
                gpWeight[g]
            );

            Matrix3 F =
                deformationGradient(x, conn, s);

            double J = determinant(F);

            if (!isfinite(J) || J <= 0.0)
                throw runtime_error(
                    "Invalid J during residual assembly."
                );

            double p = effectivePressure(
                pressureMultiplier[gpIndex],
                J
            );

            MaterialResult m =
                evaluateMaterial(
                    F,
                    p,
                    committed[gpIndex],
                    true
                );

            for (int a = 0; a < 4; ++a) {

                int node = conn[a];

                double fx =
                    m.P.a[0][0] * s.dNdx[a] +
                    m.P.a[0][1] * s.dNdy[a];

                double fy =
                    m.P.a[1][0] * s.dNdx[a] +
                    m.P.a[1][1] * s.dNdy[a];

                R[2*node] += fx * s.weight;
                R[2*node+1] += fy * s.weight;
            }
        }
    }

    return R;
}

// ---------------------- Boundary conditions -----------------

struct BoundaryConditions {
    vector<int> prescribedDofs;
    Vector target;
    bool enforceZeroMeanBottomUx = false;
};

BoundaryConditions makeBoundaryConditions(
    double imposedTopUy,
    bool useMeanBottomUxConstraint = true)
{
    BoundaryConditions bc;

    bc.target.assign(nDOF, 0.0);

    // Bottom: uy = 0.
    for (int i = 0; i <= nx; ++i) {

        int node = i;

        bc.prescribedDofs.push_back(
            2*node+1
        );
    }

    // Either enforce zero mean horizontal displacement on the complete
    // bottom edge with a Lagrange multiplier, or (for the tangent check only)
    // retain the original single-node horizontal anchor.
    bc.enforceZeroMeanBottomUx = useMeanBottomUxConstraint;
    if (!useMeanBottomUxConstraint)
        bc.prescribedDofs.push_back(0);

    // Top: prescribed vertical displacement.
    for (int i = 0; i <= nx; ++i) {

        int node = ny*(nx+1)+i;

        int dof = 2*node+1;

        bc.prescribedDofs.push_back(dof);

        bc.target[dof] = imposedTopUy;
    }

    sort(
        bc.prescribedDofs.begin(),
        bc.prescribedDofs.end()
    );

    bc.prescribedDofs.erase(
        unique(
            bc.prescribedDofs.begin(),
            bc.prescribedDofs.end()
        ),
        bc.prescribedDofs.end()
    );

    return bc;
}

BoundaryConditions makeShearBoundaryConditions(double imposedTopUx)
{
    BoundaryConditions bc;
    bc.target.assign(nDOF, 0.0);

    // Bottom edge fixed in both directions.
    for (int i = 0; i <= nx; ++i) {
        int node = i;
        bc.prescribedDofs.push_back(2*node);
        bc.prescribedDofs.push_back(2*node+1);
    }

    // Top edge: prescribed horizontal displacement; vertical displacement zero.
    for (int i = 0; i <= nx; ++i) {
        int node = ny*(nx+1)+i;
        bc.prescribedDofs.push_back(2*node);
        bc.prescribedDofs.push_back(2*node+1);
        bc.target[2*node] = imposedTopUx;
    }

    sort(bc.prescribedDofs.begin(), bc.prescribedDofs.end());
    bc.prescribedDofs.erase(
        unique(bc.prescribedDofs.begin(), bc.prescribedDofs.end()),
        bc.prescribedDofs.end()
    );
    return bc;
}

void applyBoundaryResidual(
    Vector& R,
    const Vector& x,
    const BoundaryConditions& bc)
{
    for (int dof : bc.prescribedDofs)
        R[dof] = x[dof] - bc.target[dof];

    if (bc.enforceZeroMeanBottomUx) {
        double meanConstraint = 0.0;
        const double lambda = x[bottomUxMultiplierDOF];

        for (int i = 0; i <= nx; ++i) {
            const int node = i; // bottom-edge node numbering
            const int uxDof = 2*node;
            meanConstraint += x[uxDof];
            R[uxDof] += lambda;
        }

        // The additional equation is sum(u_x) = 0.
        R[bottomUxMultiplierDOF] = meanConstraint;
    }
    else {
        // Keep the extra global unknown inactive in shear and in the
        // standalone tangent-validation problem.
        R[bottomUxMultiplierDOF] = x[bottomUxMultiplierDOF];
    }
}

// ---------------------- Linear solver -----------------------

Vector solveLinearSystem(
    SparseMatrix A,
    Vector b)
{
    const int n = static_cast<int>(b.size());

    double scale = 0.0;
    for (const auto& row : A)
        for (const auto& entry : row)
            scale = max(scale, abs(entry.second));

    const double tol = max(1.0e-30, 1.0e-13 * scale);

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivotMagnitude = 0.0;

        for (int i = k; i < n; ++i) {
            auto it = A[i].find(k);
            const double value = (it == A[i].end()) ? 0.0 : abs(it->second);
            if (value > pivotMagnitude) {
                pivotMagnitude = value;
                pivot = i;
            }
        }

        if (!isfinite(pivotMagnitude) || pivotMagnitude < tol)
            throw runtime_error("Singular sparse Newton matrix.");

        if (pivot != k) {
            swap(A[k], A[pivot]);
            swap(b[k], b[pivot]);
        }

        const double diagonal = A[k].at(k);

        for (int i = k + 1; i < n; ++i) {
            auto aik = A[i].find(k);
            if (aik == A[i].end())
                continue;

            const double factor = aik->second / diagonal;
            A[i].erase(aik);

            auto pivotIt = A[k].upper_bound(k);
            for (auto it = pivotIt; it != A[k].end(); ++it) {
                const int j = it->first;
                const double updated = A[i][j] - factor * it->second;

                if (abs(updated) < 1.0e-30)
                    A[i].erase(j);
                else
                    A[i][j] = updated;
            }

            b[i] -= factor * b[k];
        }
    }

    Vector solution(n, 0.0);

    for (int i = n - 1; i >= 0; --i) {
        double value = b[i];

        for (auto it = A[i].upper_bound(i); it != A[i].end(); ++it)
            value -= it->second * solution[it->first];

        auto diagonalIt = A[i].find(i);
        if (diagonalIt == A[i].end() ||
            !isfinite(diagonalIt->second) ||
            abs(diagonalIt->second) < tol)
            throw runtime_error("Zero diagonal in sparse back substitution.");

        solution[i] = value / diagonalIt->second;
        if (!isfinite(solution[i]))
            throw runtime_error("Non-finite sparse solution.");
    }

    return solution;
}

double residualNorm(const Vector& R) {
    double fn = 0.0;

    for (int i = 0; i < nDOF; ++i)
        fn = max(
            fn,
            abs(R[i]) / referenceLoad
        );

    return fn;
}

// ---------------------- Numerical tangent -------------------

SparseMatrix numericalJacobian(
    const Vector& x,
    const Vector& baseR,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    const Vector& pressureMultiplier,
    const BoundaryConditions& bc)
{
    (void)baseR; // central-difference verification no longer needs a base residual.
    SparseMatrix K(nDOF);

    // Build the exact Q4 displacement sparsity pattern.
    // Each residual row of an element can depend on all 8 element DOFs.
    vector<vector<int>> columnRows(nDOF);

    for (const auto& element : elements) {
        vector<int> localDofs;
        localDofs.reserve(8);

        for (int node : element) {
            localDofs.push_back(2 * node);
            localDofs.push_back(2 * node + 1);
        }

        for (int column : localDofs) {
            auto& rows = columnRows[column];
            rows.insert(rows.end(), localDofs.begin(), localDofs.end());
        }
    }

    for (auto& rows : columnRows) {
        sort(rows.begin(), rows.end());
        rows.erase(unique(rows.begin(), rows.end()), rows.end());
    }

    // Structured Q4 grid: 3x3 node coloring, with separate
    // colors for x- and y-displacement components (18 groups).
    vector<vector<int>> colorGroups(18);

    for (int node = 0; node < nNodes; ++node) {
        const int i = node % (nx + 1);
        const int j = node / (nx + 1);

        const int nodeColor = (j % 3) * 3 + (i % 3);

        colorGroups[2 * nodeColor].push_back(2 * node);
        colorGroups[2 * nodeColor + 1].push_back(2 * node + 1);
    }

    // One residual evaluation per color, rather than one per DOF.
    for (const auto& group : colorGroups) {
        if (group.empty())
            continue;

        Vector xp = x;
        Vector xm = x;
        const double h = 1.0e-7;

        for (int column : group) {
            xp[column] += h;
            xm[column] -= h;
        }

        Vector Rp = assembleResidual(
            xp, nodes, elements, committed, pressureMultiplier
        );
        Vector Rm = assembleResidual(
            xm, nodes, elements, committed, pressureMultiplier
        );
        applyBoundaryResidual(Rp, xp, bc);
        applyBoundaryResidual(Rm, xm, bc);

        for (int column : group) {
            for (int row : columnRows[column])
                K[row][column] = (Rp[row] - Rm[row]) / (2.0*h);
        }
    }

    // Enforce prescribed-displacement equations exactly as in the
    // original dense implementation.
    for (int dof : bc.prescribedDofs) {
        K[dof].clear();
        K[dof][dof] = 1.0;
    }

    // The extra global unknown is inactive in the standalone finite-
    // difference tangent check and is constrained to zero there.
    K[bottomUxMultiplierDOF].clear();
    K[bottomUxMultiplierDOF][bottomUxMultiplierDOF] = 1.0;

    return K;
}

// ---------------- Analytical Q4 element tangent assembly ----------------
SparseMatrix analyticalJacobian(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    const Vector& pressureMultiplier,
    const BoundaryConditions& bc)
{
    SparseMatrix K(nDOF);
    for (int el = 0; el < nElements; ++el) {
        vector<int> conn(elements[el].begin(), elements[el].end());
        for (int g = 0; g < nGauss; ++g) {
            const int gp = el*nGauss + g;
            ShapeData shape = makeShapeData(
                gpXi[g], gpEta[g], nodes, conn, gpWeight[g]);
            Matrix3 F = deformationGradient(x, conn, shape);
            const double J = determinant(F);
            if (!isfinite(J) || J <= 0.0)
                throw runtime_error("Invalid J in analytical tangent assembly.");
            const double p = effectivePressure(pressureMultiplier[gp], J);
            MaterialTangentResult material;
            if (!evaluateMaterialWithTangent(F, p, committed[gp], material))
                throw runtime_error("Material tangent evaluation failed.");

            for (int a = 0; a < 4; ++a) {
                for (int i = 0; i < 2; ++i) {
                    const int row = 2*conn[a] + i;
                    for (int b = 0; b < 4; ++b) {
                        for (int k = 0; k < 2; ++k) {
                            const int col = 2*conn[b] + k;
                            double value = 0.0;
                            const double gradA[2] = {shape.dNdx[a], shape.dNdy[a]};
                            const double gradB[2] = {shape.dNdx[b], shape.dNdy[b]};
                            for (int Jidx = 0; Jidx < 2; ++Jidx)
                                for (int Lidx = 0; Lidx < 2; ++Lidx)
                                    value += gradA[Jidx] *
                                        material.A[i][Jidx][k][Lidx] *
                                        gradB[Lidx];
                            K[row][col] += value * shape.weight;
                        }
                    }
                }
            }
        }
    }
    for (int dof : bc.prescribedDofs) {
        K[dof].clear();
        K[dof][dof] = 1.0;
    }

    if (bc.enforceZeroMeanBottomUx) {
        // Symmetric KKT coupling for c(u) = sum(bottom u_x) = 0.
        for (int i = 0; i <= nx; ++i) {
            const int uxDof = 2*i;
            K[uxDof][bottomUxMultiplierDOF] += 1.0;
            K[bottomUxMultiplierDOF][uxDof] += 1.0;
        }
    }
    else {
        K[bottomUxMultiplierDOF].clear();
        K[bottomUxMultiplierDOF][bottomUxMultiplierDOF] = 1.0;
    }
    return K;
}

// Verify the assembled Q4 tangent against the retained colored-FD Jacobian.
// This is a one-time diagnostic; production Newton iterations use the
// analytical element tangent only.
double validateGlobalAnalyticalJacobian(
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements)
{
    activeTimeStep = compressionLoadingDt;
    Vector x(nDOF, 0.0);
    for (int n = 0; n < nNodes; ++n)
        x[2*n+1] = -0.10 * nodes[n][1];
    BoundaryConditions bc = makeBoundaryConditions(-0.10*height, false);

    vector<GaussState> committed(nTotalGauss);
    for (auto& state : committed) {
        state.branch1.mu = mu1; state.branch1.eta = eta1;
        state.branch2.mu = mu2; state.branch2.eta = eta2;
        state.branch1.invCv = identityMatrix();
        state.branch2.invCv = identityMatrix();
    }
    Vector multipliers(nTotalGauss, 0.0);
    Vector baseR = assembleResidual(x, nodes, elements, committed, multipliers);
    applyBoundaryResidual(baseR, x, bc);

    SparseMatrix Ka = analyticalJacobian(
        x, nodes, elements, committed, multipliers, bc);
    SparseMatrix Kn = numericalJacobian(
        x, baseR, nodes, elements, committed, multipliers, bc);

    double maxScaledError = 0.0;
    double maxAbsoluteError = 0.0;
    for (int i = 0; i < nDOF; ++i) {
        for (int j = 0; j < nDOF; ++j) {
            auto ia = Ka[i].find(j), in = Kn[i].find(j);
            const double a = ia == Ka[i].end() ? 0.0 : ia->second;
            const double n = in == Kn[i].end() ? 0.0 : in->second;
            const double e = abs(a-n);
            maxAbsoluteError = max(maxAbsoluteError, e);
            maxScaledError = max(maxScaledError,
                e/max({1.0,abs(a),abs(n)}));
        }
    }
    cout << "Global Q4 tangent validation vs colored FD: max abs error = "
         << scientific << maxAbsoluteError
         << ", max scaled relative error = " << maxScaledError
         << defaultfloat << "\n";
    if (!isfinite(maxScaledError) || maxScaledError > 2.0e-4)
        throw runtime_error("Global analytical FEM tangent validation failed.");
    return maxScaledError;
}

// Independent local verification against central finite differences of the
// complete stress update (including the implicit viscoelastic correctors).
double validateFullMaterialTangent()
{
    GaussState state;
    state.branch1.mu = mu1; state.branch1.eta = eta1;
    state.branch2.mu = mu2; state.branch2.eta = eta2;
    state.branch1.invCv = identityMatrix();
    state.branch2.invCv = identityMatrix();
    // A nontrivial isochoric internal state exercises eigenvector and history terms.
    state.branch1.invCv.a[0][0] = 1.08;
    state.branch1.invCv.a[1][1] = 1.0/sqrt(1.08);
    state.branch1.invCv.a[2][2] = 1.0/sqrt(1.08);
    state.branch2.invCv.a[0][0] = 0.94;
    state.branch2.invCv.a[1][1] = 1.0/sqrt(0.94);
    state.branch2.invCv.a[2][2] = 1.0/sqrt(0.94);

    const Matrix3 testFList[] = {
        identityMatrix(),
        [](){ Matrix3 F=identityMatrix(); F.a[0][0]=0.94; F.a[1][1]=1.03; F.a[0][1]=0.025; return F; }(),
        [](){ Matrix3 F=identityMatrix(); F.a[0][0]=1.07; F.a[1][1]=0.96; F.a[1][0]=-0.035; return F; }()
    };
    const double h = 2.0e-7;
    double maxScaledError = 0.0;
    double maxAbsError = 0.0;
    const double multiplier = 0.0;

    for (const Matrix3& F : testFList) {
        const double J = determinant(F);
        const double p = effectivePressure(multiplier, J);
        MaterialTangentResult tangent;
        if (!evaluateMaterialWithTangent(F, p, state, tangent))
            throw runtime_error("Full material tangent validation evaluation failed.");

        for (int k = 0; k < 2; ++k) {
            for (int l = 0; l < 2; ++l) {
                Matrix3 Fp=F, Fm=F;
                Fp.a[k][l] += h;
                Fm.a[k][l] -= h;
                MaterialResult mp = evaluateMaterial(
                    Fp, effectivePressure(multiplier, determinant(Fp)), state, true);
                MaterialResult mm = evaluateMaterial(
                    Fm, effectivePressure(multiplier, determinant(Fm)), state, true);
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        const double numerical = (mp.P.a[i][j]-mm.P.a[i][j])/(2.0*h);
                        const double analytical = tangent.A[i][j][k][l];
                        const double error = abs(analytical-numerical);
                        maxAbsError = max(maxAbsError, error);
                        maxScaledError = max(maxScaledError,
                            error/max({1.0,abs(analytical),abs(numerical)}));
                    }
                }
            }
        }
    }
    cout << "Full algorithmic material tangent validation: max abs error = "
         << scientific << maxAbsError
         << ", max scaled relative error = " << maxScaledError
         << defaultfloat << "\n";
    if (!isfinite(maxScaledError) || maxScaledError > 2.0e-5)
        throw runtime_error("Full algorithmic material tangent validation failed.");
    return maxScaledError;
}

// ---------------------- Newton solve ------------------------

bool solveNewton(
    Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    const Vector& pressureMultiplier,
    const BoundaryConditions& bc,
    int& iterations)
{
    for (
        iterations = 0;
        iterations < maxNewtonIterations;
        ++iterations)
    {
        Vector R =
            assembleResidual(
                x,
                nodes,
                elements,
                committed,
                pressureMultiplier
            );

        applyBoundaryResidual(R, x, bc);

        double norm0 = residualNorm(R);

        cout
            << "      Newton "
            << setw(2) << iterations
            << " | residual = "
            << scientific << norm0
            << '\n';

        if (!isfinite(norm0))
            return false;

        if (norm0 < newtonTolerance)
            return true;

        SparseMatrix K =
            analyticalJacobian(
                x,
                nodes,
                elements,
                committed,
                pressureMultiplier,
                bc
            );

        Vector rhs(nDOF);

        for (int i = 0; i < nDOF; ++i)
            rhs[i] = -R[i];

        Vector increment;

        try {
            increment =
                solveLinearSystem(K, rhs);
        }
        catch (const exception& e) {

            cerr
                << "      Linear solver: "
                << e.what()
                << '\n';

            return false;
        }

        bool accepted = false;

        double factor = 1.0;

        for (int ls = 0; ls < maxLineSearch; ++ls) {

            Vector candidate = x;

            for (int i = 0; i < nDOF; ++i)
                candidate[i] += factor * increment[i];

            Vector Rc;

            try {

                Rc =
                    assembleResidual(
                        candidate,
                        nodes,
                        elements,
                        committed,
                        pressureMultiplier
                    );

                applyBoundaryResidual(
                    Rc,
                    candidate,
                    bc
                );
            }
            catch (...) {
                factor *= 0.5;
                continue;
            }

            double candidateNorm =
                residualNorm(Rc);

            if (
                isfinite(candidateNorm) &&
                candidateNorm <
                    norm0 * (1.0 - 1.0e-4 * factor)
            ) {
                x.swap(candidate);
                accepted = true;
                break;
            }

            factor *= 0.5;
        }

        if (!accepted) {
            cerr << "      Newton line search failed.\n";
            return false;
        }
    }

    return false;
}

// ---------------------- Local J diagnostics -----------------

JStatistics calculateJStatistics(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements)
{
    JStatistics d;

    double totalReferenceVolume = 0.0;
    double totalCurrentVolume = 0.0;

    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        for (int g = 0; g < nGauss; ++g) {

            ShapeData s =
                makeShapeData(
                    gpXi[g],
                    gpEta[g],
                    nodes,
                    conn,
                    gpWeight[g]
                );

            Matrix3 F =
                deformationGradient(x, conn, s);

            double J = determinant(F);

            if (!isfinite(J) || J <= 0.0)
                throw runtime_error(
                    "Invalid J in J diagnostics."
                );

            totalReferenceVolume += s.weight;
            totalCurrentVolume += J*s.weight;

            d.minJ = min(d.minJ, J);
            d.maxJ = max(d.maxJ, J);

            d.maxError =
                max(d.maxError, abs(J-1.0));
        }
    }

    if (totalReferenceVolume <= 0.0)
        throw runtime_error(
            "Invalid reference volume in diagnostics."
        );

    d.averageJ =
        totalCurrentVolume / totalReferenceVolume;

    d.volumeRatio = d.averageJ;

    return d;
}

// ---------------------- Augmented Lagrangian solve ----------

bool solveTimeStepAugmented(
    Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    Vector& pressureMultiplier,
    const BoundaryConditions& bc,
    int& totalNewtonIterations,
    int& outerIterations,
    double& finalJError)
{
    totalNewtonIterations = 0;
    finalJError = numeric_limits<double>::max();

    for (
        outerIterations = 0;
        outerIterations < maxAugmentedIterations;
        ++outerIterations)
    {
        cout
            << "    Augmented iteration "
            << outerIterations+1
            << "/" << maxAugmentedIterations
            << '\n';

        int newtonIterations = 0;

        bool converged =
            solveNewton(
                x,
                nodes,
                elements,
                committed,
                pressureMultiplier,
                bc,
                newtonIterations
            );

        totalNewtonIterations += newtonIterations;

        if (!converged) {
            cerr << "    Newton equilibrium failed.\n";
            return false;
        }

        JStatistics stats =
            calculateJStatistics(
                x,
                nodes,
                elements
            );

        finalJError = stats.maxError;

        cout
            << "      min J = " << stats.minJ
            << " | max J = " << stats.maxJ
            << " | max |J-1| = " << stats.maxError
            << '\n';

        // Update one independent multiplier per Gauss point.
        for (int el = 0; el < nElements; ++el) {

            vector<int> conn(
                elements[el].begin(),
                elements[el].end()
            );

            for (int g = 0; g < nGauss; ++g) {

                int index = el*nGauss+g;

                ShapeData s =
                    makeShapeData(
                        gpXi[g],
                        gpEta[g],
                        nodes,
                        conn,
                        gpWeight[g]
                    );

                Matrix3 F =
                    deformationGradient(x, conn, s);

                double J = determinant(F);

                pressureMultiplier[index] +=
                    bulkPenalty * (J-1.0);
            }
        }

        if (finalJError <= localJTolerance) {

            cout
                << "    Local incompressibility tolerance reached.\n";

            return true;
        }
    }

    cerr
        << "    Augmented Lagrangian did not reach the local J tolerance.\n";

    return false;
}

// ---------------------- Commit internal variables -----------

void commitInternalVariables(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    vector<GaussState>& committed)
{
    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        for (int g = 0; g < nGauss; ++g) {

            ShapeData s =
                makeShapeData(
                    gpXi[g],
                    gpEta[g],
                    nodes,
                    conn,
                    gpWeight[g]
                );

            Matrix3 F =
                deformationGradient(x, conn, s);

            ViscoBranch b1 =
                committed[el*nGauss+g].branch1;

            ViscoBranch b2 =
                committed[el*nGauss+g].branch2;

            if (!updateBranchImplicitExponential(F, b1, activeTimeStep) ||
                !updateBranchImplicitExponential(F, b2, activeTimeStep))
            {
                throw runtime_error(
                    "Failed to commit implicit exponential viscoelastic variables."
                );
            }

            committed[el*nGauss+g].branch1 = b1;
            committed[el*nGauss+g].branch2 = b2;
        }
    }
}

// ---------------------- Reaction force -----------------------

double calculateTopReaction(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    const Vector& pressureMultiplier,
    int component)
{
    Vector internalForce(nDispDOF, 0.0);

    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        for (int g = 0; g < nGauss; ++g) {

            int index = el*nGauss+g;

            ShapeData s =
                makeShapeData(
                    gpXi[g],
                    gpEta[g],
                    nodes,
                    conn,
                    gpWeight[g]
                );

            Matrix3 F =
                deformationGradient(x, conn, s);

            double J = determinant(F);

            double p =
                  effectivePressure(
                  pressureMultiplier[index],
                  J
                 );

            MaterialResult m =
                evaluateMaterial(
                    F,
                    p,
                    committed[index],
                    false
                );

            for (int a = 0; a < 4; ++a) {

                int node = conn[a];

                double forceComponent =
                    m.P.a[component][0] * s.dNdx[a] +
                    m.P.a[component][1] * s.dNdy[a];

                internalForce[2*node+component] +=
                    forceComponent*s.weight;
            }
        }
    }

    double force = 0.0;

    for (int i = 0; i <= nx; ++i) {

        int node = ny*(nx+1)+i;

        force += internalForce[2*node+component];
    }

    return force;
}


// ---------------- Nominal-stress branch decomposition ----------------
// The three deviatoric branches are converted to first Piola stress,
// integrated into their own internal-force vectors, and evaluated on the
// same prescribed top boundary as the total reaction.
array<double,3> calculateTopBranchReactions(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    int component)
{
    array<Vector,3> internalForce = {
        Vector(nDispDOF, 0.0),
        Vector(nDispDOF, 0.0),
        Vector(nDispDOF, 0.0)
    };

    for (int el = 0; el < nElements; ++el) {
        vector<int> conn(elements[el].begin(), elements[el].end());

        for (int g = 0; g < nGauss; ++g) {
            const int index = el*nGauss + g;
            ShapeData s = makeShapeData(
                gpXi[g], gpEta[g], nodes, conn, gpWeight[g]);

            Matrix3 F = deformationGradient(x, conn, s);
            Matrix3 invF;
            if (!inverse(F, invF))
                throw runtime_error("Singular F in branch reaction decomposition.");

            const Matrix3 invFT = transpose(invF);
            const Matrix3 B0 = multiply(F, transpose(F));

            const Matrix3 tauEq =
                calculateOgdenStress(B0, muInfinity, alphaOgden);
            const Matrix3 tau1 =
                calculateBranchStress(F, committed[index].branch1);
            const Matrix3 tau2 =
                calculateBranchStress(F, committed[index].branch2);

            const array<Matrix3,3> tauBranches = {tauEq, tau1, tau2};

            for (int branch = 0; branch < 3; ++branch) {
                const Matrix3 Pbranch =
                    multiply(tauBranches[branch], invFT);

                for (int a = 0; a < 4; ++a) {
                    const int node = conn[a];
                    const double forceComponent =
                        Pbranch.a[component][0] * s.dNdx[a] +
                        Pbranch.a[component][1] * s.dNdy[a];

                    internalForce[branch][2*node + component] +=
                        forceComponent * s.weight;
                }
            }
        }
    }

    array<double,3> reactions = {};
    for (int i = 0; i <= nx; ++i) {
        const int node = ny*(nx+1) + i;
        for (int branch = 0; branch < 3; ++branch)
            reactions[branch] += internalForce[branch][2*node + component];
    }

    return reactions;
}

double calculateBranchSharePercent(
    double branchNominalStress,
    double totalNominalStress)
{
    if (abs(totalNominalStress) <= 1.0e-12)
        return numeric_limits<double>::quiet_NaN();

    return 100.0 * branchNominalStress / totalNominalStress;
}

// ---------------------- Element output data -----------------

void calculateCellData(
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const vector<GaussState>& committed,
    const Vector& pressureMultiplier,
    vector<array<double,11>>& cellData)
{
    cellData.resize(nElements);

    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        ShapeData sc =
            makeShapeData(
                0.0,
                0.0,
                nodes,
                conn
            );

        Matrix3 Fc =
            deformationGradient(x, conn, sc);

        double exx =
            0.5 * (
                Fc.a[0][0]*Fc.a[0][0] +
                Fc.a[1][0]*Fc.a[1][0] - 1.0
            );

        double eyy =
            0.5 * (
                Fc.a[0][1]*Fc.a[0][1] +
                Fc.a[1][1]*Fc.a[1][1] - 1.0
            );

        double gxy =
            Fc.a[0][0]*Fc.a[0][1] +
            Fc.a[1][0]*Fc.a[1][1];

        double sxx = 0.0;
        double syy = 0.0;
        double sxy = 0.0;

        double pavg = 0.0;
        double javg = 0.0;

        double minJ = numeric_limits<double>::max();
        double maxJ = -numeric_limits<double>::max();
        double maxError = 0.0;

        double wSum = 0.0;

        for (int g = 0; g < nGauss; ++g) {

            int index = el*nGauss+g;

            ShapeData s =
                makeShapeData(
                    gpXi[g],
                    gpEta[g],
                    nodes,
                    conn,
                    gpWeight[g]
                );

            Matrix3 F =
                deformationGradient(x, conn, s);

            double J = determinant(F);

            double p =
                   effectivePressure(
                   pressureMultiplier[index],
                   J
                  );

            MaterialResult m =
                evaluateMaterial(
                    F,
                    p,
                    committed[index],
                    false
                );

            double w = s.weight;

            // Cauchy stress = Kirchhoff stress / J.
            sxx += (m.tau.a[0][0] / J)*w;
            syy += (m.tau.a[1][1] / J)*w;
            sxy += (m.tau.a[0][1] / J)*w;

            pavg += p*w;
            javg += J*w;

            minJ = min(minJ, J);
            maxJ = max(maxJ, J);

            maxError =
                max(maxError, abs(J-1.0));

            wSum += w;
        }

        cellData[el] = {
            exx,
            eyy,
            gxy,
            sxx/wSum,
            syy/wSum,
            sxy/wSum,
            pavg/wSum,
            javg/wSum,
            minJ,
            maxJ,
            maxError
        };
    }
}

// ---------------------- VTK output --------------------------

void writeVTK(
    const string& filename,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const Vector& x,
    const vector<array<double,11>>& cellData)
{
    ofstream vtk(filename);

    if (!vtk)
        throw runtime_error(
            "Cannot create VTK: " + filename
        );

    vtk
        << "# vtk DataFile Version 3.0\n"
        << "C-Brain Budday implicit exponential viscoelastic FEM\n"
        << "ASCII\n";

    vtk
        << "DATASET UNSTRUCTURED_GRID\n";

    vtk
        << "POINTS "
        << nNodes
        << " double\n";

    for (const auto& n : nodes)
        vtk << n[0] << " " << n[1] << " 0\n";

    vtk
        << "\nCELLS "
        << nElements << " "
        << nElements*5 << "\n";

    for (const auto& e : elements)
        vtk
            << "4 "
            << e[0] << " "
            << e[1] << " "
            << e[2] << " "
            << e[3] << "\n";

    vtk
        << "\nCELL_TYPES "
        << nElements << "\n";

    for (int e = 0; e < nElements; ++e)
        vtk << "9\n";

    vtk
        << "\nPOINT_DATA "
        << nNodes
        << "\nVECTORS displacement_m double\n";

    for (int i = 0; i < nNodes; ++i)
        vtk
            << x[2*i] << " "
            << x[2*i+1] << " 0\n";

    vtk
        << "\nSCALARS displacement_magnitude_m double 1\n"
        << "LOOKUP_TABLE default\n";

    for (int i = 0; i < nNodes; ++i) {

        vtk
            << sqrt(
                x[2*i]*x[2*i] +
                x[2*i+1]*x[2*i+1]
            )
            << "\n";
    }

    vtk
        << "\nCELL_DATA "
        << nElements
        << "\n";

    const char* names[11] = {
        "GreenLagrange_strain_xx",
        "GreenLagrange_strain_yy",
        "GreenLagrange_engineering_shear_xy",
        "Cauchy_stress_xx_Pa",
        "Cauchy_stress_yy_Pa",
        "Cauchy_stress_xy_Pa",
        "pressure_Pa",
        "Jacobian_J_average",
        "Jacobian_J_min",
        "Jacobian_J_max",
        "Jacobian_max_abs_error"
    };

    for (int k = 0; k < 11; ++k) {

        vtk
            << "\nSCALARS "
            << names[k]
            << " double 1\n"
            << "LOOKUP_TABLE default\n";

        for (int e = 0; e < nElements; ++e)
            vtk << cellData[e][k] << "\n";
    }
}

// ---------------------- PVD output --------------------------

void writePVDCollection(
    const string& filename,
    const vector<string>& vtkFiles,
    const vector<double>& times)
{
    ofstream pvd(filename);

    if (!pvd)
        throw runtime_error(
            "Cannot create PVD: " + filename
        );

    pvd
        << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"Collection\" version=\"0.1\" "
        << "byte_order=\"LittleEndian\">\n"
        << "<Collection>\n";

    for (size_t i = 0; i < vtkFiles.size(); ++i) {

        pvd
            << "<DataSet timestep=\""
            << setprecision(12) << times[i]
            << "\" group=\"\" part=\"0\" file=\""
            << vtkFiles[i]
            << "\"/>\n";
    }

    pvd
        << "</Collection>\n"
        << "</VTKFile>\n";
}

// ---------------------- CSV diagnostics ---------------------

void writeGaussCSV(
    ofstream& csv,
    const string& experiment,
    int step,
    double time,
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements,
    const Vector& pressureMultiplier)
{
    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        for (int g = 0; g < nGauss; ++g) {

            int index = el*nGauss+g;

            ShapeData s =
                makeShapeData(
                    gpXi[g],
                    gpEta[g],
                    nodes,
                    conn,
                    gpWeight[g]
                );

            Matrix3 F =
                deformationGradient(x, conn, s);

            double J = determinant(F);

            double p =
                   effectivePressure(
                  pressureMultiplier[index],
                  J
                 );

            csv
                << experiment << ","
                << step << ","
                << time << ","
                << el+1 << ","
                << g+1 << ","
                << gpXi[g] << ","
                << gpEta[g] << ","
                << J << ","
                << p << ","
                << abs(J-1.0) << ","
                << s.weight
                << "\n";
        }
    }

    csv.flush();
}

void writeElementCSV(
    ofstream& csv,
    const string& experiment,
    int step,
    double time,
    const Vector& x,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements)
{
    for (int el = 0; el < nElements; ++el) {

        vector<int> conn(
            elements[el].begin(),
            elements[el].end()
        );

        double minJ = numeric_limits<double>::max();
        double maxJ = -numeric_limits<double>::max();

        double sumJ = 0.0;
        double maxError = 0.0;

        double totalWeight = 0.0;

        for (int g = 0; g < nGauss; ++g) {

            ShapeData s =
                makeShapeData(
                    gpXi[g],
                    gpEta[g],
                    nodes,
                    conn,
                    gpWeight[g]
                );

            Matrix3 F =
                deformationGradient(x, conn, s);

            double J = determinant(F);

            minJ = min(minJ, J);
            maxJ = max(maxJ, J);

            sumJ += J*s.weight;

            maxError =
                max(maxError, abs(J-1.0));

            totalWeight += s.weight;
        }

        double averageJ = sumJ/totalWeight;

        csv
            << experiment << ","
            << step << ","
            << time << ","
            << el+1 << ","
            << minJ << ","
            << maxJ << ","
            << averageJ << ","
            << maxError
            << "\n";
    }

    csv.flush();
}

// ---------------------- Experiment --------------------------

void runExperiment(
    LoadingMode mode,
    const vector<array<double,2>>& nodes,
    const vector<array<int,4>>& elements)
{
    const bool compression =
        (mode == LoadingMode::Compression);
    const bool tension =
        (mode == LoadingMode::Tension);
    const bool shear =
        (mode == LoadingMode::Shear);

    const string name =
        compression ? "compression" :
        (tension ? "tension" : "shear");

    const double targetStretch =
        compression ? compressionStretch :
        (tension ? tensionStretch : 1.0);

    const double targetShearGamma = 0.20;
    const double targetTopUy =
        shear ? 0.0 : (targetStretch-1.0)*height;
    const double targetTopUx =
        shear ? targetShearGamma*height : 0.0;

    // Select an independently configurable loading increment for each mode.
    const double loadingDt =
        compression ? compressionLoadingDt :
        (tension ? tensionLoadingDt : shearLoadingDt);

    // Shear uses a 2 s ramp; compression and tension keep the 1 s ramp.
    const double loadingDuration =
        shear ? shearLoadingRampTime : loadingRampTime;

    // The requested durations must be integer multiples of their increments.
    const int loadingSteps =
        static_cast<int>(round(loadingDuration / loadingDt));
    const int relaxationSteps =
        static_cast<int>(round(holdTime / relaxationDt));
    const int nTimeSteps = loadingSteps + relaxationSteps;

    if (loadingSteps < 1 || relaxationSteps < 1 ||
        abs(loadingSteps * loadingDt - loadingDuration) > 1.0e-10 ||
        abs(relaxationSteps * relaxationDt - holdTime) > 1.0e-10) {
        throw runtime_error(
            "Loading/relaxation duration must be an integer multiple "
            "of its corresponding time step."
        );
    }

    const string experimentName =
        compression ? "Compression" :
        (tension ? "Tension" : "Shear");
    const fs::path outDir =
        fs::path("results") / ("Brain Relaxation, " + experimentName);

    fs::create_directories(outDir);

    // Initial viscoelastic state.
    vector<GaussState> committed(nTotalGauss);

    for (auto& s : committed) {

        s.branch1.mu = mu1;
        s.branch1.eta = eta1;
        s.branch1.invCv = identityMatrix();

        s.branch2.mu = mu2;
        s.branch2.eta = eta2;
        s.branch2.invCv = identityMatrix();
    }

    // Displacement unknowns only.
    Vector x(nDOF, 0.0);

    // Independent local pressure multiplier at every Gauss point.
    Vector pressureMultiplier(
        nTotalGauss,
        0.0
    );

    vector<string> vtkFiles;
    vector<double> outputTimes;

    ofstream csv(
        outDir/(name+"_results.csv")
    );

    ofstream gaussCSV(
        outDir/(name+"_gauss_point_diagnostics.csv")
    );

    ofstream elementCSV(
        outDir/(name+"_element_diagnostics.csv")
    );

    ofstream globalCSV(
        outDir/(name+"_global_diagnostics.csv")
    );

    if (!csv || !gaussCSV || !elementCSV || !globalCSV)
        throw runtime_error(
            "Cannot create one or more CSV output files."
        );

    csv
        << "time_s,loading_parameter,"
        << "top_reaction_force_N,nominal_stress_Pa,"
        << "equilibrium_branch_nominal_stress_Pa,"
        << "branch1_nominal_stress_Pa,"
        << "branch2_nominal_stress_Pa,"
        << "equilibrium_branch_share_pct,"
        << "branch1_share_pct,"
        << "branch2_share_pct,"
        << "average_cauchy_stress_xx_Pa,"
        << "average_cauchy_stress_yy_Pa,"
        << "average_cauchy_stress_xy_Pa,"
        << "min_uy_m,max_uy_m,max_displacement_m,"
        << "min_J,max_J,average_J,max_abs_J_error,"
        << "newton_iterations,augmented_iterations\n";

    gaussCSV
        << "experiment,step,time_s,element,gauss_point,"
        << "xi,eta,J,pressure_Pa,abs_J_error,"
        << "reference_weight_m3\n";

    elementCSV
        << "experiment,step,time_s,element,"
        << "min_J,max_J,average_J,max_abs_J_error\n";

    globalCSV
        << "time_s,loading_parameter,"
        << "min_J,max_J,average_J,max_abs_J_error,"
        << "volume_ratio\n";

    csv << setprecision(12);
    gaussCSV << setprecision(12);
    elementCSV << setprecision(12);
    globalCSV << setprecision(12);

    cout
        << "\n====================================================\n"
        << "Starting " << name << " relaxation experiment (Budday implicit exponential)\n"
        << (shear ? "Target shear gamma = " : "Target stretch = ")
        << (shear ? targetShearGamma : targetStretch) << "\n"
        << "Loading duration = " << loadingDuration << " s\n"
        << "Loading dt = " << loadingDt << " s\n"
        << "Loading steps = " << loadingSteps << "\n"
        << "Relaxation duration = " << holdTime << " s\n"
        << "Relaxation dt = " << relaxationDt << " s\n"
        << "Relaxation steps = " << relaxationSteps << "\n"
        << "Viscoelastic integration = Budday-style implicit exponential (fixed phase dt)\n"
        << "Bulk penalty = " << bulkPenalty << " Pa\n"
        << "Local J tolerance = " << localJTolerance << "\n"
        << (shear
            ? "Shear BC: bottom edge fixed in x and y\n"
            : "Compression/tension BC: bottom mean ux = 0 via Lagrange multiplier\n")
        << "Output folder: " << outDir.string() << "\n"
        << "====================================================\n";

    for (int step = 1; step <= nTimeSteps; ++step) {

        const bool loadingPhase = (step <= loadingSteps);
        int relaxationStep = step - loadingSteps;

        // Use a different time increment for loading and relaxation.
        activeTimeStep = loadingPhase ? loadingDt : relaxationDt;

        double time = loadingPhase
            ? step * loadingDt
            : loadingDuration + relaxationStep * relaxationDt;

        double ramp = loadingPhase
            ? min(1.0, time/loadingDuration)
            : 1.0;

        double imposedUy =
            ramp*targetTopUy;
        double imposedUx =
            ramp*targetTopUx;

        // Compression/tension use stretch lambda; shear uses engineering gamma.
        double currentLoadingParameter =
            shear ? imposedUx/height :
            (1.0+imposedUy/height);

        BoundaryConditions bc =
            shear
            ? makeShearBoundaryConditions(imposedUx)
            : makeBoundaryConditions(imposedUy);

        cout
            << "\n[" << name << "] "
            << "step " << step << "/" << nTimeSteps
            << " | phase = " << (loadingPhase ? "Loading" : "Relaxation")
            << " | dt = " << activeTimeStep
            << " s | t = " << time
            << " s | "
            << (shear ? "gamma = " : "lambda = ")
            << currentLoadingParameter
            << "\n";

        int totalNewtonIterations = 0;
        int outerIterations = 0;

        double finalJError = 0.0;

        try {

            bool converged =
                solveTimeStepAugmented(
                    x,
                    nodes,
                    elements,
                    committed,
                    pressureMultiplier,
                    bc,
                    totalNewtonIterations,
                    outerIterations,
                    finalJError
                );

            if (!converged) {

                throw runtime_error(
                    "Time step did not satisfy equilibrium "
                    "and local incompressibility."
                );
            }

            // Commit viscoelastic state once after convergence.
            commitInternalVariables(
                x,
                nodes,
                elements,
                committed
            );
        }
        catch (const exception& e) {

            throw runtime_error(
                "At "+name+
                " step "+to_string(step)+
                " (t="+to_string(time)+" s): "+
                e.what()
            );
        }

        double minUy =
            numeric_limits<double>::max();

        double maxUy =
            -numeric_limits<double>::max();

        double maxDisp = 0.0;

        for (int n = 0; n < nNodes; ++n) {

            double ux = x[2*n];
            double uy = x[2*n+1];

            minUy = min(minUy, uy);
            maxUy = max(maxUy, uy);

            maxDisp =
                max(
                    maxDisp,
                    sqrt(ux*ux+uy*uy)
                );
        }

        JStatistics stats =
            calculateJStatistics(
                x,
                nodes,
                elements
            );

        double reaction =
            calculateTopReaction(
                x,
                nodes,
                elements,
                committed,
                pressureMultiplier,
                shear ? 0 : 1
            );

        double nominalStress =
            reaction/originalArea;

        // Decompose the nominal reaction into the three deviatoric
        // constitutive branches using their own first Piola stresses.
        // For compression/tension the reaction component is y; for shear it is x.
        const array<double,3> branchReactions =
            calculateTopBranchReactions(
                x, nodes, elements, committed, shear ? 0 : 1);

        const double equilibriumNominalStress =
            branchReactions[0] / originalArea;
        const double branch1NominalStress =
            branchReactions[1] / originalArea;
        const double branch2NominalStress =
            branchReactions[2] / originalArea;

        const double equilibriumSharePct =
            calculateBranchSharePercent(equilibriumNominalStress, nominalStress);
        const double branch1SharePct =
            calculateBranchSharePercent(branch1NominalStress, nominalStress);
        const double branch2SharePct =
            calculateBranchSharePercent(branch2NominalStress, nominalStress);

        // Calculate element-averaged Cauchy stresses for the main CSV.
        // calculateCellData stores Cauchy stress in entries 3, 4 and 5.
        vector<array<double,11>> cellData;

        calculateCellData(
            x,
            nodes,
            elements,
            committed,
            pressureMultiplier,
            cellData
        );

        double averageCauchyStressXX = 0.0;
        double averageCauchyStressYY = 0.0;
        double averageCauchyStressXY = 0.0;

        for (const auto& cd : cellData) {
            averageCauchyStressXX += cd[3];
            averageCauchyStressYY += cd[4];
            averageCauchyStressXY += cd[5];
        }

        if (cellData.empty())
            throw runtime_error("No element data available for Cauchy stress averaging.");

        const double numberOfElements = static_cast<double>(cellData.size());
        averageCauchyStressXX /= numberOfElements;
        averageCauchyStressYY /= numberOfElements;
        averageCauchyStressXY /= numberOfElements;

        // Main time-series CSV.
        csv
            << time << ","
            << currentLoadingParameter << ","
            << reaction << ","
            << nominalStress << ","
            << equilibriumNominalStress << ","
            << branch1NominalStress << ","
            << branch2NominalStress << ","
            << equilibriumSharePct << ","
            << branch1SharePct << ","
            << branch2SharePct << ","
            << averageCauchyStressXX << ","
            << averageCauchyStressYY << ","
            << averageCauchyStressXY << ","
            << minUy << ","
            << maxUy << ","
            << maxDisp << ","
            << stats.minJ << ","
            << stats.maxJ << ","
            << stats.averageJ << ","
            << stats.maxError << ","
            << totalNewtonIterations << ","
            << outerIterations+1
            << "\n";

        csv.flush();

        // Detailed Gauss-point output.
        writeGaussCSV(
            gaussCSV,
            name,
            step,
            time,
            x,
            nodes,
            elements,
            pressureMultiplier
        );

        // Element-level output.
        writeElementCSV(
            elementCSV,
            name,
            step,
            time,
            x,
            nodes,
            elements
        );

        // Global diagnostics.
        globalCSV
            << time << ","
            << currentLoadingParameter << ","
            << stats.minJ << ","
            << stats.maxJ << ","
            << stats.averageJ << ","
            << stats.maxError << ","
            << stats.volumeRatio
            << "\n";

        globalCSV.flush();

        // Reuse cellData already calculated for the main CSV.
        ostringstream filename;

        filename
            << "step_"
            << setw(4)
            << setfill('0')
            << step
            << ".vtk";

        writeVTK(
            (outDir/filename.str()).string(),
            nodes,
            elements,
            x,
            cellData
        );

        vtkFiles.push_back(filename.str());
        outputTimes.push_back(time);

        cout
            << "  Step completed"
            << " | reaction = " << reaction << " N"
            << " | nominal stress = " << nominalStress << " Pa"
            << " | branch nominal stresses = ["
            << equilibriumNominalStress << ", "
            << branch1NominalStress << ", "
            << branch2NominalStress << "] Pa"
            << " | min J = " << stats.minJ
            << " | max J = " << stats.maxJ
            << " | average J = " << stats.averageJ
            << " | max |J-1| = " << stats.maxError
            << "\n";
    }

    // Final VTK.
    vector<array<double,11>> finalData;

    calculateCellData(
        x,
        nodes,
        elements,
        committed,
        pressureMultiplier,
        finalData
    );

    fs::path finalVTK =
        outDir/"brain_visco_final.vtk";

    writeVTK(
        finalVTK.string(),
        nodes,
        elements,
        x,
        finalData
    );

    // PVD collection.
    writePVDCollection(
        (outDir/"brain_visco_series.pvd").string(),
        vtkFiles,
        outputTimes
    );

    csv.close();
    gaussCSV.close();
    elementCSV.close();
    globalCSV.close();

    cout
        << "\nFinished " << name << " experiment.\n"
        << "Main CSV: "
        << (outDir/(name+"_results.csv")).string()
        << "\n"
        << "Gauss CSV: "
        << (outDir/(name+"_gauss_point_diagnostics.csv")).string()
        << "\n"
        << "Element CSV: "
        << (outDir/(name+"_element_diagnostics.csv")).string()
        << "\n"
        << "Global CSV: "
        << (outDir/(name+"_global_diagnostics.csv")).string()
        << "\n"
        << "PVD: "
        << (outDir/"brain_visco_series.pvd").string()
        << "\n"
        << "Final VTK: "
        << finalVTK.string()
        << "\n"
        << "VTK time steps: "
        << vtkFiles.size()
        << "\n";
}

// ---------------------- Main --------------------------------

int main() {

    try {

        cout << fixed << setprecision(6);
        validateExponentialCorrectorTangent();
        validateFullMaterialTangent();

        cout
            << "===============================================\n"
            << " C-Brain: local incompressible viscoelastic FEM\n"
            << "===============================================\n";

        cout
            << "Mesh: " << nx << " x " << ny << " Q4 elements\n"
            << "Nodes: " << nNodes << "\n"
            << "Elements: " << nElements << "\n"
            << "Gauss points: " << nTotalGauss << "\n"
            << "Displacement DOFs: " << nDispDOF << "\n"
            << "Additional bottom-edge Lagrange multiplier DOF: "
            << bottomUxMultiplierDOF << "\n"
            << "Total system DOFs: " << nDOF << "\n"
            << "muInfinity = " << muInfinity << " Pa\n"
            << "mu1 = " << mu1 << " Pa\n"
            << "mu2 = " << mu2 << " Pa\n"
            << "eta1 = " << eta1 << " Pa.s\n"
            << "eta2 = " << eta2 << " Pa.s\n"
            << "Instantaneous shear modulus = "
            << instantaneousShear << " Pa\n"
            << "Augmented penalty = "
            << bulkPenalty << " Pa\n"
            << "Local J tolerance = "
            << localJTolerance << "\n"
            << "Compression loading dt = " << compressionLoadingDt << " s\n"
            << "Tension loading dt = " << tensionLoadingDt << " s\n"
            << "Shear loading dt = " << shearLoadingDt << " s\n"
            << "Compression/Tension loading duration = " << loadingRampTime << " s\n"
            << "Shear loading duration = " << shearLoadingRampTime << " s\n"
            << "Relaxation dt = " << relaxationDt << " s\n"
            << "Relaxation duration = " << holdTime << " s\n";

        vector<array<double,2>> nodes;
        vector<array<int,4>> elements;

        generateMesh(nodes, elements);
        validateGlobalAnalyticalJacobian(nodes, elements);

        cout
            << "Reference volume = "
            << calculateReferenceVolume(nodes, elements)
            << " m^3\n";

        bool anyExperimentSelected = false;

        if (RUN_COMPRESSION_RELAXATION) {
            anyExperimentSelected = true;
            runExperiment(
                LoadingMode::Compression,
                nodes,
                elements
            );
        }

        if (RUN_TENSION_RELAXATION) {
            anyExperimentSelected = true;
            runExperiment(
                LoadingMode::Tension,
                nodes,
                elements
            );
        }

        if (RUN_SHEAR_RELAXATION) {
            anyExperimentSelected = true;
            runExperiment(
                LoadingMode::Shear,
                nodes,
                elements
            );
        }

        if (!anyExperimentSelected) {
            cout << "\nNo relaxation experiment was selected.\n";
        }
        else {
            cout << "\nSelected relaxation experiments completed.\n";
            cout << "Only enabled experiments were executed.\n";
            cout << "Output folders are located in the ./results directory.\n";
        }

        return 0;
    }
    catch (const exception& e) {

        cerr
            << "\nFATAL ERROR: "
            << e.what()
            << "\n";

        return 1;
    }
}