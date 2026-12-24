import unittest
from dataclasses import replace

from zero_trust import (
    ZeroTrustAdmissionController,
    create_simulated_clients,
    get_simulated_credential
)


class TestZeroTrustAdmission(unittest.TestCase):

    def setUp(self):
        self.clients = create_simulated_clients()
        self.controller = ZeroTrustAdmissionController(self.clients)

    def test_registered_clients_are_admitted(self):
        """All registered clients should pass admission checks."""

        for client_id in self.clients:
            with self.subTest(client_id=client_id):
                result = self.controller.evaluate(
                    client_id=client_id,
                    credential=get_simulated_credential(client_id),
                    round_number=1
                )

                self.assertTrue(result.admitted)
                self.assertTrue(result.identity_check)
                self.assertTrue(result.authentication_check)
                self.assertTrue(result.device_check)
                self.assertTrue(result.authorisation_check)

    def test_unregistered_client_is_rejected(self):
        """An unknown client should fail identity verification."""

        result = self.controller.evaluate(
            client_id="client_5",
            credential="UNKNOWN-SECRET",
            round_number=1
        )

        self.assertFalse(result.admitted)
        self.assertFalse(result.identity_check)
        self.assertEqual(
            result.reason,
            "Client identity is not registered"
        )

    def test_invalid_credential_is_rejected(self):
        """An incorrect credential should fail authentication."""

        result = self.controller.evaluate(
            client_id="client_1",
            credential="INVALID-SECRET",
            round_number=1
        )

        self.assertFalse(result.admitted)
        self.assertTrue(result.identity_check)
        self.assertFalse(result.authentication_check)
        self.assertEqual(result.reason, "Authentication failed")

    def test_unregistered_device_is_rejected(self):
        self._test_device_failure(registered_device=False)

    def test_device_integrity_failure_is_rejected(self):
        self._test_device_failure(integrity_ok=False)

    def test_patch_non_compliance_is_rejected(self):
        self._test_device_failure(patch_compliant=False)

    def test_unapproved_software_is_rejected(self):
        self._test_device_failure(approved_software=False)

    def _test_device_failure(self, **posture_changes):
        """Verify that a failed device-posture condition prevents admission."""

        client = self.clients["client_1"]

        modified_posture = replace(
            client.device_posture,
            **posture_changes
        )

        self.clients["client_1"] = replace(
            client,
            device_posture=modified_posture
        )

        result = self.controller.evaluate(
            client_id="client_1",
            credential=get_simulated_credential("client_1"),
            round_number=1
        )

        self.assertFalse(result.admitted)
        self.assertTrue(result.identity_check)
        self.assertTrue(result.authentication_check)
        self.assertFalse(result.device_check)
        self.assertFalse(result.authorisation_check)

        self.assertEqual(
            result.reason,
            "Device posture requirements not satisfied"
        )

    def test_unauthorised_client_is_rejected(self):
        """A registered but unauthorised client should be rejected."""

        client = self.clients["client_1"]

        self.clients["client_1"] = replace(
            client,
            authorised=False
        )

        result = self.controller.evaluate(
            client_id="client_1",
            credential=get_simulated_credential("client_1"),
            round_number=1
        )

        self.assertFalse(result.admitted)
        self.assertTrue(result.identity_check)
        self.assertTrue(result.authentication_check)
        self.assertTrue(result.device_check)
        self.assertFalse(result.authorisation_check)

        self.assertEqual(
            result.reason,
            "Client is not authorised for this round"
        )

    def test_round_zero_is_rejected(self):
        """Federation round zero should not be permitted."""

        self._test_invalid_round(0)

    def test_round_twenty_one_is_rejected(self):
        """Federation round beyond the configured limit should be rejected."""

        self._test_invalid_round(21)

    def _test_invalid_round(self, round_number):
        result = self.controller.evaluate(
            client_id="client_1",
            credential=get_simulated_credential("client_1"),
            round_number=round_number
        )

        self.assertFalse(result.admitted)
        self.assertTrue(result.identity_check)
        self.assertTrue(result.authentication_check)
        self.assertTrue(result.device_check)
        self.assertFalse(result.authorisation_check)

    def test_round_twenty_is_admitted(self):
        """The final configured federation round should be permitted."""

        result = self.controller.evaluate(
            client_id="client_1",
            credential=get_simulated_credential("client_1"),
            round_number=20
        )

        self.assertTrue(result.admitted)
        self.assertTrue(result.authorisation_check)


if __name__ == "__main__":
    unittest.main(verbosity=2)