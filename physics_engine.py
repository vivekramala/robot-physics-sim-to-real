import numpy as np

class RobotPhysicsSimulator:
    """
    Multi-body Robot-Terrain Contact Dynamics Simulator
    Simulates longitudinal vehicle dynamics, wheel-ground contact mechanics,
    Coulomb friction cone saturation, and terrain slope effects.
    """
    def __init__(self, mass=15.0, wheel_radius=0.12, wheel_inertia=0.08):
        self.mass = mass                 # Robot mass (kg)
        self.r = wheel_radius            # Wheel radius (m)
        self.Iw = wheel_inertia          # Wheel moment of inertia (kg*m^2)
        self.g = 9.81                    # Gravity (m/s^2)
        
    def simulate_trajectory(self, params, target_torque_profile, slope_deg=5.0, duration=4.0, dt=0.01):
        """
        Simulates vehicle motion given physical parameters:
        params = [friction_mu, damping_b, motor_efficiency]
        """
        mu, b_viscous, k_motor = params
        slope_rad = np.deg2rad(slope_deg)
        
        t = np.arange(0, duration, dt)
        N = len(t)
        
        v = np.zeros(N)       # Linear velocity (m/s)
        omega = np.zeros(N)   # Wheel angular velocity (rad/s)
        x = np.zeros(N)       # Position (m)
        slip = np.zeros(N)    # Wheel slip ratio
        friction_force = np.zeros(N)
        
        # Normal contact force
        Fn = self.mass * self.g * np.cos(slope_rad)
        max_friction = mu * Fn  # Coulomb friction limit
        
        for i in range(N - 1):
            applied_torque = target_torque_profile[i] * k_motor
            
            # Kinematic wheel linear speed
            v_wheel = self.r * omega[i]
            
            # Calculate wheel slip ratio s in [-1, 1]
            denom = max(abs(v_wheel), abs(v[i]), 1e-3)
            s = (v_wheel - v[i]) / denom
            slip[i] = np.clip(s, -1.0, 1.0)
            
            # Contact traction force (tangential contact mechanics with Coulomb limit)
            # Linear contact stiffness transitioning into Coulomb saturation
            k_contact = 800.0  # Contact stiffness
            raw_Ft = k_contact * (v_wheel - v[i])
            Ft = np.clip(raw_Ft, -max_friction, max_friction)
            friction_force[i] = Ft
            
            # External forces: Friction traction - Gravity component - Aerodynamic/Rolling drag
            F_drag = 0.5 * 1.2 * 0.3 * (v[i]**2) * np.sign(v[i]) + 0.02 * Fn * np.sign(v[i])
            F_grav = self.mass * self.g * np.sin(slope_rad)
            F_net = Ft - F_grav - F_drag
            
            # Equations of Motion (Euler-Cromer integration)
            a_lin = F_net / self.mass
            v[i+1] = max(0.0, v[i] + a_lin * dt)  # No reverse rolling in forward drive
            x[i+1] = x[i] + v[i+1] * dt
            
            # Rotational dynamics of wheel
            torque_net = applied_torque - (Ft * self.r) - (b_viscous * omega[i])
            alpha = torque_net / self.Iw
            omega[i+1] = max(0.0, omega[i] + alpha * dt)
            
        slip[-1] = slip[-2]
        friction_force[-1] = friction_force[-2]
        
        return {
            't': t,
            'v': v,
            'omega': omega,
            'x': x,
            'slip': slip,
            'friction_force': friction_force
        }

    def compute_rmse(self, v_sim, v_real):
        """Root Mean Square Error between simulated and physical telemetry."""
        return np.sqrt(np.mean((v_sim - v_real)**2))
    
    def system_identification(self, real_telemetry, target_torque, initial_guess, iterations=40):
        """
        Coordinate descent parameter optimization to calibrate simulation to real telemetry.
        Tunes: [mu, damping, motor_efficiency]
        """
        v_real = real_telemetry['v']
        best_params = np.array(initial_guess, dtype=float)
        
        sim_init = self.simulate_trajectory(best_params, target_torque)
        best_error = self.compute_rmse(sim_init['v'], v_real)
        
        history = [best_error]
        step_sizes = np.array([0.05, 0.02, 0.05])
        
        for it in range(iterations):
            improved = False
            for p_idx in range(len(best_params)):
                for direction in [1.0, -1.0]:
                    candidate_params = best_params.copy()
                    candidate_params[p_idx] += direction * step_sizes[p_idx]
                    
                    # Physical constraint bounds
                    if candidate_params[0] < 0.1 or candidate_params[0] > 1.2: continue # mu
                    if candidate_params[1] < 0.01 or candidate_params[1] > 0.8: continue # damping
                    if candidate_params[2] < 0.5 or candidate_params[2] > 1.5: continue # efficiency
                    
                    res = self.simulate_trajectory(candidate_params, target_torque)
                    err = self.compute_rmse(res['v'], v_real)
                    
                    if err < best_error:
                        best_error = err
                        best_params = candidate_params
                        improved = True
                        break
            
            # Anneal step size
            step_sizes *= 0.96
            history.append(best_error)
            
        return best_params, history
