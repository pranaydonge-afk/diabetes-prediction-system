document.getElementById("predictionForm").addEventListener("submit", async function (e) {
    e.preventDefault();

    const submitBtn = document.getElementById("submitBtn");
    const resultBox = document.getElementById("resultBox");
    const resultTitle = document.getElementById("resultTitle");
    const resultProb = document.getElementById("resultProb");

    submitBtn.disabled = true;
    submitBtn.textContent = "Analyzing...";

    const payload = {
        gender: document.getElementById("gender").value,
        age: document.getElementById("age").value,
        hypertension: document.getElementById("hypertension").value,
        heart_disease: document.getElementById("heart_disease").value,
        smoking_history: document.getElementById("smoking_history").value,
        bmi: document.getElementById("bmi").value,
        HbA1c_level: document.getElementById("HbA1c_level").value,
        blood_glucose_level: document.getElementById("blood_glucose_level").value
    };

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (data.status === "success") {
            resultBox.classList.remove("hidden", "result-low", "result-high");
            
            if (data.prediction === 1) {
                resultBox.classList.add("result-high");
            } else {
                resultBox.classList.add("result-low");
            }

            resultTitle.textContent = data.message;
            resultProb.textContent = `Estimated Probability: ${data.probability}%`;
        } else {
            alert("Error: " + data.message);
        }
    } catch (error) {
        alert("Failed to connect to the prediction server.");
        console.error(error);
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Predict Diabetes Risk";
    }
});
