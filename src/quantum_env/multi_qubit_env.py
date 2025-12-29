# src/quantum_env/multi_qubit_env.py

import numpy as np
import qutip as qt
from gymnasium import spaces

from .base_env import BaseQuantumEnv

class MultiQubitEnv(BaseQuantumEnv):
    """A multi-qubit environment for DRL-based quantum control.

    This environment simulates a multi-qubit system with configurable noise
    models and provides an interface compliant with the Gymnasium API.
    """

    def __init__(self, n_qubits, config):
        super().__init__(n_qubits, config)

        # Define action and observation spaces
        self.action_space = spaces.Box(
            low=self.config["action_low"], 
            high=self.config["action_high"], 
            shape=(self.n_qubits * self.config["control_params"],), 
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, 
            shape=(2**self.n_qubits,), 
            dtype=np.float32
        )

        # Initialize quantum system
        self._initialize_system()

    def _initialize_system(self):
        """Initializes the quantum operators and states."""
        self.H_drift = self._create_drift_hamiltonian()
        self.H_controls = self._create_control_hamiltonians()
        self.initial_state = self._create_initial_state()
        self.target_state = self._create_target_state()
        self.state = self.initial_state.copy()

    def _create_drift_hamiltonian(self):
        """Creates the drift Hamiltonian for the system."""
        # Example: ZZ interaction
        H_drift = qt.tensor([qt.sigmaz()] * self.n_qubits)
        return H_drift

    def _create_control_hamiltonians(self):
        """Creates the control Hamiltonians for the system."""
        H_controls = []
        for i in range(self.n_qubits):
            op_list = [qt.qeye(2)] * self.n_qubits
            op_list[i] = qt.sigmax()
            H_controls.append(qt.tensor(op_list))
        return H_controls

    def _create_initial_state(self):
        """Creates the initial state of the system."""
        return qt.tensor([qt.basis(2, 0)] * self.n_qubits)

    def _create_target_state(self):
        """Creates the target state for the control task."""
        # Example: GHZ state
        psi = (qt.tensor([qt.basis(2, 0)] * self.n_qubits) + 
               qt.tensor([qt.basis(2, 1)] * self.n_qubits)) / np.sqrt(2)
        return qt.ket2dm(psi)

    def step(self, action):
        """Evolves the system for one time step."""
        # 1. Construct the total Hamiltonian
        H_total = self.H_drift + sum(action[i] * self.H_controls[i] for i in range(self.n_qubits))

        # 2. Evolve the state using QuTiP's solver
        result = qt.mesolve(H_total, self.state, [0, self.config["dt"]], [], [])
        self.state = result.states[-1]

        # 3. Calculate the reward (fidelity)
        fidelity = qt.fidelity(self.state, self.target_state)
        reward = -np.log10(1 - fidelity + 1e-9)

        # 4. Check for termination
        terminated = fidelity >= self.config["fidelity_threshold"]
        truncated = False

        # 5. Get the observation
        observation = self._get_observation()

        return observation, reward, terminated, truncated, {"fidelity": fidelity}

    def reset(self, seed=None, options=None):
        """Resets the environment to its initial state."""
        super().reset(seed=seed)
        self.state = self.initial_state.copy()
        observation = self._get_observation()
        return observation, {"fidelity": 0.0}

    def _get_observation(self):
        """Returns the current observation of the system."""
        return np.array(self.state.full()).flatten().real
