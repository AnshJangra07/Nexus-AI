"""Test helpers: a thin client wrapper that registers orgs/users and uploads documents."""

import itertools

from fastapi.testclient import TestClient

from nexus_ai.container import Container

PASSWORD = "CorrectHorse#Battery9"
_counter = itertools.count(1)


class Api:
    def __init__(self, client: TestClient, container: Container):
        self.client = client
        self.container = container

    def headers(self, token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    def register(self, org: str | None = None, email: str | None = None) -> dict:
        n = next(_counter)
        email = email or f"admin{n}@org{n}.example"
        response = self.client.post("/api/v1/auth/register", json={
            "organization": org or f"Org {n}", "full_name": "Admin Person",
            "email": email, "password": PASSWORD})
        assert response.status_code == 201, response.text
        body = response.json()
        return {"token": body["access_token"], "user": body["user"], "email": email}

    def create_user(self, admin: dict, **fields) -> dict:
        n = next(_counter)
        payload = {"email": f"user{n}@x.example", "full_name": "Some Person", "password": PASSWORD,
                   "role": "employee", "department": "engineering", "clearance": 1} | fields
        response = self.client.post("/api/v1/users", json=payload, headers=self.headers(admin["token"]))
        assert response.status_code == 201, response.text
        return {"email": payload["email"], "id": response.json()["id"], "token": self.login(payload["email"])}

    def login(self, email: str, password: str = PASSWORD) -> str:
        response = self.client.post("/api/v1/auth/login", json={"email": email, "password": password})
        assert response.status_code == 200, response.text
        return response.json()["access_token"]

    def upload(self, who: dict, name: str, text: str, drain: bool = True, **form):
        response = self.client.post(
            "/api/v1/documents", headers=self.headers(who["token"]),
            files={"file": (name, text.encode(), "text/plain")}, data=form)
        if drain:
            self.container.worker.drain()
        return response

    def ask(self, who: dict, question: str) -> dict:
        response = self.client.post("/api/v1/query", json={"question": question},
                                    headers=self.headers(who["token"]))
        assert response.status_code == 200, response.text
        return response.json()

    def search(self, who: dict, query: str, **extra):
        return self.client.post("/api/v1/search", json={"query": query, **extra},
                                headers=self.headers(who["token"]))

    def get(self, who: dict, path: str):
        return self.client.get(f"/api/v1{path}", headers=self.headers(who["token"]))

    def post(self, who: dict, path: str, **kwargs):
        return self.client.post(f"/api/v1{path}", headers=self.headers(who["token"]), **kwargs)

    def put(self, who: dict, path: str, **kwargs):
        return self.client.put(f"/api/v1{path}", headers=self.headers(who["token"]), **kwargs)

    def delete(self, who: dict, path: str):
        return self.client.delete(f"/api/v1{path}", headers=self.headers(who["token"]))

    def patch(self, who: dict, path: str, **kwargs):
        return self.client.patch(f"/api/v1{path}", headers=self.headers(who["token"]), **kwargs)


LEAVE = ("Employees receive 24 days of paid annual leave each year. Leave must be approved by "
         "the manager three working days in advance. Unused leave carries over up to 10 days.")
