// script.js

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("planet-form");
    const resultDiv = document.getElementById("result");

    form.addEventListener("submit", async (event) => {
        event.preventDefault(); // prevent page reload

        // Collect form data
        const formData = new FormData(form);
        const data = {};
        formData.forEach((value, key) => {
            data[key] = value;
        });

        // Clear previous result
        resultDiv.innerHTML = "Predicting...";

        try {
            // Send POST request to Flask endpoint
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            // Display the prediction
            if (result.prediction) {
                resultDiv.innerHTML = `<strong>Prediction:</strong> ${result.prediction}`;
            } else if (result.error) {
                resultDiv.innerHTML = `<span style="color:red;">Error: ${result.error}</span>`;
            }
        } catch (err) {
            console.error("Error:", err);
            resultDiv.innerHTML = `<span style="color:red;">An unexpected error occurred.</span>`;
        }
    });
});
