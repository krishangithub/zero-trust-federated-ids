from dataclasses import dataclass
from hashlib import sha256
from typing import Dict


@dataclass
class DevicePosture:
    registered_device: bool
    integrity_ok: bool
    patch_compliant: bool
    approved_software: bool


@dataclass
class ClientIdentity:
    client_id: str
    credential_hash: str
    device_posture: DevicePosture
    authorised: bool


@dataclass
class AdmissionResult:
    client_id: str
    admitted: bool
    identity_check: bool
    authentication_check: bool
    device_check: bool
    authorisation_check: bool
    reason: str


def hash_credential(credential: str) -> str:
    """Hash a simulated client credential."""
    return sha256(credential.encode("utf-8")).hexdigest()


class ZeroTrustAdmissionController:

    def __init__(self, registered_clients: Dict[str, ClientIdentity]):
        self.registered_clients = registered_clients

    def evaluate(
        self,
        client_id: str,
        credential: str,
        round_number: int
    ) -> AdmissionResult:

        # 1. Identity verification
        client = self.registered_clients.get(client_id)

        if client is None:
            return AdmissionResult(
                client_id, False, False, False, False, False,
                "Client identity is not registered"
            )

        # 2. Authentication
        authentication_ok = (
            hash_credential(credential) == client.credential_hash
        )

        if not authentication_ok:
            return AdmissionResult(
                client_id, False, True, False, False, False,
                "Authentication failed"
            )

        # 3. Device posture verification
        posture = client.device_posture

        device_ok = all([
            posture.registered_device,
            posture.integrity_ok,
            posture.patch_compliant,
            posture.approved_software
        ])

        if not device_ok:
            return AdmissionResult(
                client_id, False, True, True, False, False,
                "Device posture requirements not satisfied"
            )

        # 4. Policy authorisation
        authorisation_ok = (
            client.authorised and 1 <= round_number <= 20
        )

        if not authorisation_ok:
            return AdmissionResult(
                client_id, False, True, True, True, False,
                "Client is not authorised for this round"
            )

        return AdmissionResult(
            client_id, True, True, True, True, True,
            "All admission checks passed"
        )


def create_simulated_clients():

    clients = {}

    for i in range(1, 5):

        client_id = f"client_{i}"
        credential = f"SIMULATED-SECRET-{i}"

        clients[client_id] = ClientIdentity(
            client_id=client_id,
            credential_hash=hash_credential(credential),
            device_posture=DevicePosture(
                registered_device=True,
                integrity_ok=True,
                patch_compliant=True,
                approved_software=True
            ),
            authorised=True
        )

    return clients


def get_simulated_credential(client_id: str) -> str:
    """Return a test credential for the local simulation."""
    client_number = client_id.split("_")[1]
    return f"SIMULATED-SECRET-{client_number}"