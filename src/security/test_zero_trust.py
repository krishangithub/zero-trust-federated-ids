from zero_trust import (
    ZeroTrustAdmissionController,
    create_simulated_clients,
    get_simulated_credential
)


clients = create_simulated_clients()

controller = ZeroTrustAdmissionController(clients)


print("\n--- Registered client tests ---")

for client_id in clients:

    result = controller.evaluate(
        client_id=client_id,
        credential=get_simulated_credential(client_id),
        round_number=1
    )

    print(
        client_id,
        "| Admitted:", result.admitted,
        "| Reason:", result.reason
    )


print("\n--- Unregistered client test ---")

result = controller.evaluate(
    client_id="client_5",
    credential="UNKNOWN-SECRET",
    round_number=1
)

print(
    "client_5",
    "| Admitted:", result.admitted,
    "| Reason:", result.reason
)


print("\n--- Invalid credential test ---")

result = controller.evaluate(
    client_id="client_1",
    credential="INVALID-SECRET",
    round_number=1
)

print(
    "client_1",
    "| Admitted:", result.admitted,
    "| Reason:", result.reason
)