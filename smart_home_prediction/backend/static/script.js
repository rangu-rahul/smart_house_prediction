document.addEventListener("DOMContentLoaded", function() {
    const form = document.querySelector("form");
    const btn = document.getElementById("predictBtn");

    if(form && btn) {
        form.addEventListener("submit", function() {
            btn.disabled = true;
            btn.innerHTML = '⏳ Analyzing... <span class="spinner-border spinner-border-sm"></span>';
            document.querySelector(".glass-card").style.opacity = "0.9";
        });
    }
});