# Sun

**A simple, private daylight planner.** Find estimated sunrise, solar noon, sunset and daylight hours for a place and date, so it's easier to make a little room outside.

## Try it

Open [`index.html`](./index.html) in any modern browser. No build step, account, API key, install, or internet connection is needed after the file is downloaded.

To put it online for everyone, enable **GitHub Pages** in the repository's **Settings → Pages**, choose **Deploy from a branch**, select `main` and `/ (root)`, then save. GitHub will show the live site URL there once it finishes publishing.

## Use the planner

1. Enter a place name and its latitude and longitude, or choose **Use my location** and allow the browser's location prompt.
2. Check the UTC offset for the place. It defaults to your device's current offset; change it if your location differs or daylight-saving time applies on the selected date. Half-hour offsets are supported.
3. Choose a date and select **Plan my daylight**.

The planner shows sunrise, solar noon, sunset and estimated daylight duration. It also recognizes dates with continuous daylight or night at polar latitudes. Your last place and coordinates are saved only in your browser's local storage; location is requested only when you press the location button.

## How it works

Sun times are calculated in the browser from the date and coordinates using a compact solar-position approximation. They are estimates, not a weather forecast or a guarantee of actual visibility; terrain, buildings and atmospheric conditions can change what you see. No data is sent to a server, and the app loads no external libraries or trackers.

## Contributing

Issues and pull requests are welcome. Keep the app dependency-free, accessible, and useful on small screens.
