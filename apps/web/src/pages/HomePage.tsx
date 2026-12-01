import styles from "./HomePage.module.css";

const DATA_EXPLORER_URL = "https://kirchhausenlab.github.io/tklab_data_explorer/projects/fastfib/";
const LAB_URL = "https://github.com/kirchhausenlab";

export default function HomePage() {
  return (
    <section className={styles.home}>
      <div className={styles.intro}>
        <h1 className={styles.title}>FastFIB</h1>
        <p className={styles.note}>Choose a step in the top menu to start.</p>
        <p className={styles.note}>
          You can also explore our{" "}
          <a className={styles.link} href={DATA_EXPLORER_URL} target="_blank" rel="noreferrer">
            publicly available data
          </a>
          .
        </p>
      </div>
      <footer className={styles.footer}>
        <p>
          Developed by the{" "}
          <a className={styles.link} href={LAB_URL} target="_blank" rel="noreferrer">
            Kirchhausen Lab
          </a>
          . If you use FastFIB in your work, please cite FastFIB.
        </p>
      </footer>
    </section>
  );
}
