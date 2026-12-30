import numpy as np
import pinocchio as pin

# --- 1. Load URDF & Create Data Scratchpad ---
URDF_PATH = "/tmp/fr3.urdf"  # Starts from root dir. 
EE_FRAME = "fr3_hand_tcp"

model = pin.buildModelFromUrdf(URDF_PATH) 
data = model.createData()  # holds all intermediate FK / Jacobian results

# Look up the integer ID of the end-effector frame
ee_id = model.getFrameId(EE_FRAME)

print(f"Loaded model: {model.name}")
print(f"nq (config size): {model.nq}, nv (velocity/Jacobian cols): {model.nv}")
print(f"EE frame '{EE_FRAME}' ID: {ee_id}")

# --- 2. Initial Guess & Target ---
# Neutral config (all zeros) can be near a singularity; bend the arm slightly once you know model.nq
q = pin.neutral(model)
# Example bent arm. model.nq == 9, checked with print statement:
# q[:7] = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8])

# x_target = np.array([0.400, -0.100, 0.200])  # [x, y, z] in fr3_link0 (meters)
x_target = np.array([2.0, 0.0, 0.5])

# --- 3. Solver Hyperparameters ---
alpha = 0.2       # step size
lam = 0.05        # damping factor (try 0.0 vs 0.05 on an unreachable target later)
tol = 1e-3        # convergence tolerance (meters)
max_iters = 200

# --- 4. Iterative DLS Loop ---
for i in range(max_iters):
    # Forward kinematics for joint config `q`, then update all link/frame poses
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)

    # Current EE 3D position (shape: (3,))
    x_current = data.oMf[ee_id].translation

    # Full 6x(nv) Jacobian in world-aligned frame (rows 0:3 = linear, 3:6 = angular)
    J_full = pin.computeFrameJacobian(
        model, data, q, ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )


    # 1. Compute position error `err` (shape: (3,)) and check convergence (np.linalg.norm)
    err = x_target - x_current

    # 2: Slice `J_full` to get the 3x(nv) linear Jacobian (and decide whether to zero out finger cols if nv == 9)
    J = J_full[:3, :7]

    # 3: Solve for `dq` using DLS (tip: np.linalg.solve is cleaner than np.linalg.inv)
    # Line 1: Build the known 3x3 matrix A = (J J^T + λ² I)
    A = J @ J.T + (lam**2) * np.eye(3)
    # Line 2:
    #   y  = np.linalg.solve(A, err)   <-- finds the 3x1 vector y such that A @ y == err
    #   dq = J.T @ y                   <-- multiplies J^T by y to get the 7x1 joint step
    dq = J.T @ np.linalg.solve(A, err)

    # 4: Update `q` with step size `alpha` (use q = q + alpha * dq)
    q[:7] += alpha * dq
    
    # 5: Print `i` and error norm so you can watch convergence
    err_norm = np.linalg.norm(err)
    print(f"Iteration: {i} | Error Norm: {err_norm}")

    if err_norm <= tol:
        print(f"Converged at {err_norm} at iter {i}")
        break
    

print("Final q:", q)