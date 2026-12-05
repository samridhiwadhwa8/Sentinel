async function request(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail =
      typeof body.detail === "string"
        ? body.detail
        : `Request failed (${response.status})`;
    throw new Error(detail);
  }

  return body;
}

export function getHealth() {
  return request("/api/health");
}

export function getEvaluation() {
  return request("/api/evaluation");
}

export function querySentinel(question, topK) {
  return request("/api/sentinel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK }),
  });
}
