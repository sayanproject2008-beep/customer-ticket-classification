
const form = document.getElementById("ticketForm");

const loading = document.getElementById("loading");
const result = document.getElementById("result");
const error = document.getElementById("error");

const queue = document.getElementById("queue");
const confidence = document.getElementById("confidence");

const submitBtn = document.getElementById("submitBtn");


form.addEventListener("submit", async function(event) {

    event.preventDefault();

    const subject = document.getElementById("subject").value.trim();
    const body = document.getElementById("body").value.trim();

    result.classList.add("hidden");
    error.classList.add("hidden");

    if (!subject && !body) {
        error.textContent = "Please enter your ticket details.";
        error.classList.remove("hidden");
        return;
    }

    loading.classList.remove("hidden");
    submitBtn.disabled = true;

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                subject: subject,
                body: body
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        queue.textContent = data.predicted_queue;

        confidence.textContent =
            (data.confidence * 100).toFixed(2) + "%";

        result.classList.remove("hidden");

    }

    catch (err) {

        error.textContent = err.message;
        error.classList.remove("hidden");

    }

    finally {

        loading.classList.add("hidden");
        submitBtn.disabled = false;

    }

});
