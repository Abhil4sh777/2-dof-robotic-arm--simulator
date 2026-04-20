import numpy as np
import matplotlib.pyplot as plt

def main():
    # ---------------------------
    # Initialization
    # ---------------------------
    L1 = float(input("Enter arm link 1 length: "))          # length_1
    L2 = float(input("Enter arm link 2 length: "))          # length_2

    theta1 = 0.1      # joint_angle_1 (radians)
    theta2 = 0.1      # joint_angle_2 (radians)

    # ---------------------------
    # Forward Kinematics
    # ---------------------------
    # Joint 1 position (base at origin)
    x0, y0 = 0, 0

    # Current end-effector position
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)

    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)

    plt.ion()

    # Plot links as line graph
    fig, ax = plt.subplots()
    line, = ax.plot([x0,x1,x2], [y0,y1,y2], marker='o')   # create empty line

    # Formatting
    x_end = L1 + L2 + 3
    y_end = L1 + L2 + 3
    ax.set_xlim(-x_end, x_end)
    ax.set_ylim(-y_end, y_end)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)

    pause=0.075
    plt.pause(pause)

    # Target coordinates
    while True:
            try:
                x_target = float(input("Enter x_target: "))
                y_target = float(input("Enter y_target: "))

                # Distance from origin
                distance = np.sqrt(x_target**2 + y_target**2)

                if distance <= (L1 + L2):
                    print("✅ Target is reachable")
                    break
                else:
                    print("❌ Target out of reach. Try again.")
                    print(f"Max reach = {L1 + L2}, Your distance = {distance:.2f}")

            except ValueError:
                print("⚠️ Invalid input. Enter numeric values.")

    # Target point (red)
    target_point, = ax.plot(x_target, y_target, 'ro', markersize=8)

    plt.pause(pause)

    # ---------------------------
    # Iterative IK Solver
    # ---------------------------
    max_iters = 400
    alpha = 0.05   # step size (learning rate)

    for i in range(max_iters):

        # Error (dx)
        dx = np.array([
            x_target - x2,
            y_target - y2
        ])

        # Stop if close enough
        if np.linalg.norm(dx) < 1e-3:
            break

        # ---------------------------
        # Jacobian Matrix (2x2)
        # ---------------------------
        J = np.array([
            [-L1 * np.sin(theta1) - L2 * np.sin(theta1 + theta2), -L2 * np.sin(theta1 + theta2)],
            [L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2), L2 * np.cos(theta1 + theta2)]
        ])

        # ---------------------------
        # Check determinant
        # ---------------------------
        det_J = np.linalg.det(J)

        if abs(det_J) > 1e-6:
            # Regular inverse
            J_inv = np.linalg.inv(J)
        else:
            # Pseudo-inverse (handles singularity)
            J_inv = np.linalg.pinv(J)

        # ---------------------------
        # d(theta) = J^{-1} * dx
        # ---------------------------
        dtheta = J_inv @ dx

        # Update angles
        theta1 += alpha * dtheta[0]
        theta2 += alpha * dtheta[1]

        # Current end-effector position
        x1 = L1 * np.cos(theta1)
        y1 = L1 * np.sin(theta1)

        x2 = x1 + L2 * np.cos(theta1 + theta2)
        y2 = y1 + L2 * np.sin(theta1 + theta2)

        print(i)
        print("x2, y2:", x2, y2)

        line.set_data([x0, x1, x2], [y0, y1, y2])

        plt.pause(pause)

    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()