const loginForm = document.querySelector("#login-form");
const loginButton = document.querySelector("#login-button");
const loginMessage = document.querySelector("#login-message");

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const username = loginForm.username.value.trim();
  const password = loginForm.password.value;
  if (!username || !password) {
    loginMessage.textContent = "Enter your username and password.";
    return;
  }
  loginMessage.textContent = "";
  loginButton.disabled = true;
  loginButton.textContent = "Signing in";
  try {
    const response = await fetch("/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    if (response.ok) {
      window.location.assign("/");
      return;
    }
    const body = await response.json().catch(() => ({}));
    loginMessage.textContent = body.error || "Sign-in failed. Try again.";
    loginForm.password.value = "";
    loginForm.password.focus();
  } catch {
    loginMessage.textContent = "The server did not answer. Check your connection and try again.";
  }
  loginButton.disabled = false;
  loginButton.textContent = "Sign in";
});

// The public guest sign-in, printed on the page when the server offers one.
(async function showDemoAccess() {
  try {
    const response = await fetch("/api/login-info");
    const { demo } = await response.json();
    if (!demo) return;
    document.querySelector("#demo-username").textContent = demo.username;
    document.querySelector("#demo-password").textContent = demo.password;
    document.querySelector("#demo-fill").addEventListener("click", () => {
      loginForm.username.value = demo.username;
      loginForm.password.value = demo.password;
      loginButton.focus();
    });
    document.querySelector("#demo-access").hidden = false;
  } catch {
    // Without it the form still works for anyone who has an account.
  }
})();
